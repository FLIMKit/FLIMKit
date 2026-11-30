import threading

import numpy as np
from flimkit.GPU._base import (_BackendMixin, fit_window, pixel_blocks, pick_nnls, subset_solvers,
                               gpu_block_bytes, CUDA_BLOCK_BYTES)
from flimkit.FLIM.fit_tools import (TAU_FIT_UNIT_S, calibrated_chi2,
                                    calibrated_from_terms, distribution_dof,
                                    estimate_bg, coates_pileup_correction)

_MATMUL_PRECISION_LOCK = threading.Lock()

class TorchBackend(_BackendMixin):

    def __init__(self, device='cuda'):
        import torch
        self._torch = torch
        self.device = torch.device(device)

    def block_bytes(self):
        if self.device.type != 'cuda':
            return gpu_block_bytes()
        budget = gpu_block_bytes(CUDA_BLOCK_BYTES)
        try:
            free = int(self._torch.cuda.mem_get_info(self.device)[0])
        except Exception:
            return budget
        return max(1, min(budget, free // 2))

    def _matmul_full_precision(self, left, right):
        if self.device.type != 'cuda':
            return left @ right
        with _MATMUL_PRECISION_LOCK:
            previous = self._torch.get_float32_matmul_precision()
            self._torch.set_float32_matmul_precision('highest')
            try:
                return left @ right
            finally:
                self._torch.set_float32_matmul_precision(previous)

    def __repr__(self):
        return f"TorchBackend(device='{self.device}')"

    def _exact_float(self):
        return self._torch.float32 if self.device.type == 'mps' else self._torch.float64

    def _estimate_bg_batch(self, flat, valid_mask, pre_gap=5, chunk=32768):
        torch = self._torch
        n_pix, n_bins = flat.shape
        bg = np.zeros(n_pix, dtype=np.float32)
        wanted = np.flatnonzero(np.asarray(valid_mask, dtype=bool))
        if wanted.size == 0:
            return bg
        dt = torch.float32 if flat.dtype == np.float32 else self._exact_float()
        cols = torch.arange(n_bins, device=self.device)
        for first in range(0, wanted.size, chunk):
            rows = wanted[first:first + chunk]
            sub = flat[rows]
            ends = np.maximum(sub.argmax(axis=1) - pre_gap, 0)
            pre = ends >= 5
            start = torch.as_tensor(np.where(pre, 0, max(n_bins - 30, 0)), device=self.device)
            stop = torch.as_tensor(np.where(pre, ends, n_bins), device=self.device)
            x = torch.as_tensor(sub, dtype=dt, device=self.device)
            inside = (cols[None, :] >= start[:, None]) & (cols[None, :] < stop[:, None])
            vals = torch.sort(torch.where(inside, x, torch.inf), dim=1).values
            count = stop - start
            lo = vals.gather(1, ((count - 1) // 2)[:, None])[:, 0]
            hi = vals.gather(1, (count // 2)[:, None])[:, 0]
            med = torch.where(count % 2 == 1, lo, (lo + hi) / 2)
            bg[rows] = torch.clamp(med, min=0.0).cpu().numpy()
        return bg

    def _supports_float64(self):
        return self.device.type != 'mps'

    def _batched_free_tau(self, raw_valid, bg_valid, weight_valid, irf_array,
                          tcspc_res, taus_init, tau_min_s, tau_max_s, n_exp,
                          n_bins, fit_idx):
        from flimkit.GPU import torch_lm
        win = fit_window(fit_idx, n_bins)
        idx = np.arange(n_bins) if win is None else np.asarray(win)
        n_fit = len(idx)
        B = raw_valid.shape[0]
        amp_hi = float(raw_valid.max()) * 10.0
        p0 = np.concatenate([taus_init / TAU_FIT_UNIT_S,
                             np.full(n_exp, float(raw_valid.max()) / n_exp)])
        lo = np.array([float(tau_min_s) / TAU_FIT_UNIT_S] * n_exp + [0.0] * n_exp)
        hi = np.array([float(tau_max_s) / TAU_FIT_UNIT_S] * n_exp + [amp_hi] * n_exp)
        taus_out = np.zeros((B, n_exp), dtype=np.float32)
        amps_out = np.zeros((B, n_exp), dtype=np.float32)
        chi2r_out = np.full(B, np.nan)
        chi2c_out = np.full(B, np.nan)
        valid_b = np.zeros(B, dtype=bool)
        dof = max(n_fit - 2 * n_exp, 1)
        per_pixel = 8 * (6 * n_exp * n_bins + 2 * n_exp * n_fit + 4 * n_bins)
        for first, last in pixel_blocks(B, per_pixel, budget=self.block_bytes()):
            p, cost, _, num, expected, ok = torch_lm.fit_free_tau(
                self._torch, self.device,
                raw_valid[first:last].astype(np.float64),
                weight_valid[first:last].astype(np.float64),
                bg_valid[first:last].astype(np.float64),
                irf_array, idx, tcspc_res / TAU_FIT_UNIT_S, p0, lo, hi)
            taus = p[:, :n_exp]
            amps = p[:, n_exp:2 * n_exp]
            keep = ok & (amps.sum(axis=1) > 0) & np.all(np.isfinite(p), axis=1)
            order = np.argsort(taus, axis=1)
            taus = np.take_along_axis(taus, order, 1) * TAU_FIT_UNIT_S
            amps = np.take_along_axis(amps, order, 1)
            calibrated = calibrated_from_terms(num, expected, ok)
            rows = np.arange(first, last)[keep]
            taus_out[rows] = taus[keep].astype(np.float32)
            amps_out[rows] = amps[keep].astype(np.float32)
            chi2r_out[rows] = num[keep] / dof
            chi2c_out[rows] = calibrated[keep]
            valid_b[rows] = True
        return (taus_out, amps_out, chi2r_out, chi2c_out,
                np.zeros((B, n_bins), dtype=np.float32), valid_b,
                np.zeros(B, dtype=np.float32))

    def batch_fixed_tau(
        self,
        stack,
        A,
        taus_fixed,
        min_photons,
        correct_pileup,
        n_sync_px,
        progress_callback=None,
        tvb_profile=None,
        fit_tvb=False,
        fit_idx=None,
    ):
        torch = self._torch
        ny, nx, n_bins = stack.shape
        n_exp = A.shape[1]
        taus_ns = taus_fixed * 1e9
        raw = stack.reshape(ny * nx, n_bins)
        win = fit_window(fit_idx, n_bins)
        A = A if win is None else A[win]
        valid_idx = np.where(raw.sum(axis=1) >= min_photons)[0]
        maps = self._init_maps(
            ny, nx, n_exp,
            intensity = stack.sum(axis=2),
            taus_fixed_ns = taus_ns,
            free_tau = False,
        )
        if valid_idx.size == 0:
            return maps
        with_tvb = fit_tvb and tvb_profile is not None
        B_col = None
        if with_tvb:
            B_col = np.asarray(tvb_profile, dtype=np.float32)
            B_col = B_col if win is None else B_col[win]
            A_aug = np.column_stack(
                [A, B_col, np.ones(A.shape[0], dtype=np.float32)]).astype(np.float32)
            flat, gram = subset_solvers(A_aug)
        else:
            flat, gram = subset_solvers(A)
        solvers_t = torch.as_tensor(flat.astype(np.float32), device=self.device)
        def nnls(data_t):
            return pick_nnls(self._matmul_full_precision(data_t, solvers_t.T).cpu().numpy(), gram)
        n_fit = A.shape[0]
        on_device = (not with_tvb and not (correct_pileup and n_sync_px > 0)
                     and self.device.type == 'cuda')
        if on_device:
            A_exact = torch.as_tensor(A, dtype=torch.float64, device=self.device)
            win_t = None if win is None else torch.as_tensor(win, device=self.device)
        for first, last in pixel_blocks(valid_idx.size, 4 * (2 * n_bins + n_fit + flat.shape[0]),
                                        budget=self.block_bytes()):
            block = valid_idx[first:last]
            decay = raw[block].astype(np.float32)
            chi2_parts = None
            if on_device:
                bg = self._estimate_bg_batch(decay, np.ones(decay.shape[0], dtype=bool))
                decay_t = torch.as_tensor(decay, device=self.device)
                bg_t = torch.as_tensor(bg, device=self.device)
                corr_t = torch.clamp(decay_t - bg_t[:, None], min=0.0)
                if win_t is not None:
                    corr_t = corr_t[:, win_t]
                    decay_t = decay_t[:, win_t]
                amps = nnls(corr_t)
                amps_t = torch.as_tensor(amps.astype(np.float32), device=self.device)
                tvb = None
                decay_fit = None
                chi2_parts = self._chi2_terms_device(decay_t, amps_t, A_exact, bg_t)
            elif with_tvb:
                data_in = (decay if win is None else decay[:, win]).copy()
                if correct_pileup and n_sync_px > 0:
                    for row in range(data_in.shape[0]):
                        data_in[row] = coates_pileup_correction(data_in[row], n_sync_px)
                data_t = torch.as_tensor(data_in, dtype=torch.float32, device=self.device)
                coeffs = nnls(data_t)
                amps = coeffs[:, :n_exp]
                tvb = coeffs[:, n_exp]
                bg = coeffs[:, n_exp + 1]
                decay_fit = data_in
            else:
                bg = self._estimate_bg_batch(decay, np.ones(decay.shape[0], dtype=bool))
                corrected = np.maximum(decay - bg[:, None], 0.0)
                corrected = corrected if win is None else corrected[:, win]
                if correct_pileup and n_sync_px > 0:
                    for row in range(corrected.shape[0]):
                        corrected[row] = coates_pileup_correction(corrected[row], n_sync_px)
                data_t = torch.as_tensor(corrected, dtype=torch.float32, device=self.device)
                amps = nnls(data_t)
                tvb = None
                decay_fit = decay if win is None else decay[:, win]
            self._scatter_fixed_tau(
                maps,
                valid_idx = block,
                amps = amps,
                bg = bg,
                decay_valid = decay_fit,
                A = A,
                taus_ns = taus_ns,
                ny = ny, nx = nx,
                tvb = tvb,
                tvb_profile = B_col if with_tvb else None,
                chi2_parts = chi2_parts,
            )
            if progress_callback is not None:
                progress_callback(last, valid_idx.size)
        return maps

    def _chi2_terms_device(self, data_t, amps_t, A_exact, bg_t):
        torch = self._torch
        d = data_t.to(torch.float64)
        m = amps_t.to(torch.float64) @ A_exact.T + bg_t.to(torch.float64)[:, None]
        valid = (torch.isfinite(d) & (d >= 0) & torch.isfinite(m) & (m >= 0)).all(dim=1)
        numerator = ((d - m) ** 2 / torch.clamp(m, min=1.0)).sum(dim=1)
        expected = torch.clamp(m, max=1.0).sum(dim=1)
        return numerator.cpu().numpy(), expected.cpu().numpy(), valid.cpu().numpy()

    def batch_grid_scan_1exp(
        self,
        stack,
        basis_grid,
        bb_grid,
        tau_grid,
        min_photons,
        correct_pileup,
        n_sync_px,
        progress_callback=None,
        tvb_profile=None,
        fit_tvb=False,
        fit_idx=None,
    ):
        torch = self._torch
        ny, nx, n_bins = stack.shape
        N_GRID = len(tau_grid)
        raw = stack.reshape(ny * nx, n_bins)
        win = fit_window(fit_idx, n_bins)
        if win is not None:
            if fit_tvb and tvb_profile is not None:
                raise ValueError('a fit window with time-varying background is not '
                                 'supported on the GPU for one-exponential fits')
            basis_grid = basis_grid[:, win]
            bb_grid = np.maximum((basis_grid ** 2).sum(axis=1), 1e-20)
            n_fit = len(win)
        else:
            n_fit = n_bins
        valid_idx = np.where(raw.sum(axis=1) >= min_photons)[0]
        maps = self._init_maps(
            ny, nx, n_exp=1,
            intensity=stack.sum(axis=2),
            taus_fixed_ns=np.array([tau_grid[N_GRID // 2] * 1e9]),
            free_tau=True,
        )
        if valid_idx.size == 0:
            return maps
        with_tvb = fit_tvb and tvb_profile is not None
        if with_tvb:
            U, U_pinv, basis_perp, bb_perp = self._tvb_grid_prep(
                basis_grid, tvb_profile, n_bins)
            basis_t = torch.as_tensor(basis_perp, dtype=torch.float32, device=self.device)
            bbp_t = torch.as_tensor(bb_perp, dtype=torch.float32, device=self.device)
        else:
            basis_t = torch.as_tensor(basis_grid, dtype=torch.float32, device=self.device)
            bb_t = torch.as_tensor(bb_grid, dtype=torch.float32, device=self.device)
        per_pixel = 4 * (2 * n_bins + n_fit + N_GRID)
        for first, last in pixel_blocks(valid_idx.size, per_pixel,
                                        budget=self.block_bytes()):
            block = valid_idx[first:last]
            decay = raw[block].astype(np.float32)
            if with_tvb:
                data_in = decay.copy()
                if correct_pileup and n_sync_px > 0:
                    for row in range(data_in.shape[0]):
                        data_in[row] = coates_pileup_correction(data_in[row], n_sync_px)
                d_perp = self._tvb_project_data(
                    data_in.astype(np.float64), U, U_pinv).astype(np.float32)
                dperp_t = torch.as_tensor(d_perp, dtype=torch.float32, device=self.device)
                bd = self._matmul_full_precision(dperp_t, basis_t.T)
                dsq = (dperp_t ** 2).sum(dim=1)
                costs = dsq[:, None] - torch.clamp(bd, min=0.0) ** 2 / bbp_t[None, :]
                best_g = costs.argmin(dim=1).cpu().numpy()
                bd_np = bd.cpu().numpy()
                amp_v = np.maximum(
                    bd_np[np.arange(block.size), best_g] / bb_perp[best_g], 0.0)
                basis_best = basis_grid[best_g]
                resid_after = data_in.astype(np.float64) - amp_v[:, None] * basis_best
                vz = resid_after @ U_pinv.T
                self._scatter_1exp(
                    maps, valid_idx=block, tau_v=tau_grid[best_g], amp_v=amp_v,
                    bg_v=vz[:, 1].astype(np.float32), decay_valid=data_in,
                    basis_best=basis_best, ny=ny, nx=nx, n_bins=n_bins,
                    tvb=np.maximum(vz[:, 0], 0.0).astype(np.float32),
                    tvb_profile=np.asarray(tvb_profile, dtype=np.float32),
                )
            else:
                bg = self._estimate_bg_batch(decay, np.ones(decay.shape[0], dtype=bool))
                corrected = np.maximum(decay - bg[:, None], 0.0)
                if correct_pileup and n_sync_px > 0:
                    for row in range(corrected.shape[0]):
                        corrected[row] = coates_pileup_correction(
                            corrected[row], n_sync_px)
                corrected = corrected if win is None else corrected[:, win]
                dc_t = torch.as_tensor(corrected, dtype=torch.float32, device=self.device)
                bd = dc_t @ basis_t.T
                dc_sq = (dc_t ** 2).sum(dim=1)
                costs = dc_sq[:, None] - torch.clamp(bd, min=0.0) ** 2 / bb_t[None, :]
                best_g = costs.argmin(dim=1).cpu().numpy()
                bd_np = bd.cpu().numpy()
                amp_v = np.maximum(
                    bd_np[np.arange(block.size), best_g] / bb_grid[best_g], 0.0)
                self._scatter_1exp(
                    maps,
                    valid_idx = block,
                    tau_v = tau_grid[best_g],
                    amp_v = amp_v,
                    bg_v = bg,
                    decay_valid = decay if win is None else decay[:, win],
                    basis_best = basis_grid[best_g],
                    ny = ny, nx = nx,
                    n_bins = n_fit,
                )
            if progress_callback is not None:
                progress_callback(last, valid_idx.size)
        return maps

    def batch_free_tau_fit(
        self,
        stack,
        irf_array,
        tcspc_res,
        taus_init,
        tau_min_s,
        tau_max_s,
        n_exp,
        min_photons,
        correct_pileup,
        n_sync_px,
        n_steps=50,
        lr=None,
        tvb_profile=None,
        fit_tvb=False,
        fit_idx=None,
        n_sync_model=None,
    ):
        torch = self._torch
        ny, nx, n_bins = stack.shape
        taus_ns_init = taus_init * 1e9
        flat = stack.reshape(ny * nx, n_bins).astype(np.float32)
        intensity_flat = flat.sum(axis=1)
        valid_mask = intensity_flat >= min_photons
        valid_idx = np.where(valid_mask)[0]
        maps = self._init_maps(
            ny, nx, n_exp,
            intensity=stack.sum(axis=2),
            taus_fixed_ns=taus_ns_init,
            free_tau=True,
        )
        if valid_idx.size == 0:
            return maps
        fit_flat = flat
        if correct_pileup and n_sync_px > 0:
            fit_flat = flat.copy()
            for idx in valid_idx:
                fit_flat[idx] = coates_pileup_correction(flat[idx], n_sync_px)
        bg_flat = self._estimate_bg_batch(fit_flat, valid_mask)
        raw_valid = fit_flat[valid_idx].astype(np.float32)
        bg_valid = bg_flat[valid_idx].astype(np.float32)
        weight_valid = flat[valid_idx].astype(np.float32)
        B = len(valid_idx)
        on_device = (not fit_tvb and n_sync_model is None and n_exp >= 1
                     and self._supports_float64())
        if on_device:
            (taus_out, amps_out, chi2r_out, chi2c_out, _,
             valid_b, tvb_out) = self._batched_free_tau(
                raw_valid, bg_valid, weight_valid, irf_array, tcspc_res,
                taus_init, tau_min_s, tau_max_s, n_exp, n_bins, fit_idx)
        else:
            taus_out, amps_out, chi2r_out, chi2c_out, _, valid_b, tvb_out = self._scipy_parallel_free_tau_fit(
                raw_valid, bg_valid, irf_array, tcspc_res,
                taus_init, tau_min_s, tau_max_s, n_exp, n_bins,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, fit_idx=fit_idx,
                weight_valid=weight_valid, n_sync_model=n_sync_model,
            )
        self._scatter_free_tau(
            maps, valid_idx=valid_idx[valid_b],
            taus_s=taus_out[valid_b], amps=amps_out[valid_b],
            chi2_r=chi2r_out[valid_b], calibrated_values=chi2c_out[valid_b],
            ny=ny, nx=nx, n_exp=n_exp,
            tvb=tvb_out[valid_b] if fit_tvb else None,
        )
        return maps

    def batch_dist_scan_unimodal(
        self,
        stack,
        basis,
        bb_grid,
        param_pairs,
        irf_fixed,
        tcspc_res,
        n_bins,
        dist_type,
        min_photons,
        progress_callback=None,
        tvb_profile=None,
        fit_tvb=False,
        fit_idx=None,
    ):
        torch = self._torch
        ny, nx, _ = stack.shape
        flat = stack.reshape(ny * nx, n_bins).astype(np.float32)
        win = fit_window(fit_idx, n_bins)
        n_fit = n_bins if win is None else len(win)
        flat_fit = flat if win is None else flat[:, win]
        intensity_flat = flat.sum(axis=1)
        valid_mask = intensity_flat >= min_photons
        valid_idx = np.where(valid_mask)[0]
        maps = dict(
            intensity = stack.sum(axis=2),
            tau_mean_amp = np.full((ny, nx), np.nan),
            tau_mean_int = np.full((ny, nx), np.nan),
            chi2_r = np.full((ny, nx), np.nan),
            calibrated_chi2_r = np.full((ny, nx), np.nan),
            tau_center_1 = np.full((ny, nx), np.nan),
            width_1 = np.full((ny, nx), np.nan),
            alpha_1 = np.full((ny, nx), np.nan),
            frac_1 = np.full((ny, nx), np.nan),
        )
        if valid_idx.size == 0:
            return maps
        if fit_tvb and tvb_profile is not None:
            maps['tvb_scale'] = np.full((ny, nx), np.nan)
            tvb_fit = np.asarray(tvb_profile) if win is None else np.asarray(tvb_profile)[win]
            U, U_pinv, basis_perp, bb_perp = self._tvb_grid_prep(basis, tvb_fit, n_fit)
            d_valid = flat_fit[valid_idx]
            d_perp = self._tvb_project_data(d_valid.astype(np.float64), U, U_pinv).astype(np.float32)
            basis_pt = torch.as_tensor(basis_perp, dtype=torch.float32, device=self.device)
            bbp_t = torch.as_tensor(bb_perp, dtype=torch.float32, device=self.device)
            dperp_t = torch.as_tensor(d_perp, dtype=torch.float32, device=self.device)
            bd_t = self._matmul_full_precision(dperp_t, basis_pt.T)
            dsq_t = (dperp_t ** 2).sum(dim=1)
            costs_t = dsq_t[:, None] - torch.clamp(bd_t, min=0.0) ** 2 / bbp_t[None, :]
            best_g = costs_t.argmin(dim=1).cpu().numpy()
            bd_np = bd_t.cpu().numpy()
            tau_v = param_pairs[best_g, 0]
            w_v = param_pairs[best_g, 1]
            amp_v = np.maximum(bd_np[np.arange(len(valid_idx)), best_g] / bb_perp[best_g], 0.0)
            good = amp_v > 0
            tau_amp_ns = tau_v * 1e9
            tau_int_ns = (tau_v + w_v ** 2 / np.maximum(tau_v, 1e-15)) * 1e9
            basis_best = basis[best_g].astype(np.float64)
            resid_after = d_valid.astype(np.float64) - amp_v[:, None] * basis_best
            vz = resid_after @ U_pinv.T
            tvb_v = np.maximum(vz[:, 0], 0.0)
            bg_z = vz[:, 1]
            B_arr = np.asarray(tvb_fit, dtype=np.float64)
            model_v = amp_v[:, None] * basis_best + tvb_v[:, None] * B_arr[None, :] + bg_z[:, None]
            resid_v = d_valid.astype(np.float64) - model_v
            chi2_v = (resid_v ** 2 / np.maximum(model_v, 1.0)).sum(axis=1) / distribution_dof(n_fit, 1, True)
            chi2_cal_v = calibrated_chi2(d_valid, model_v, axis=1)
            yi_arr, xi_arr = np.unravel_index(valid_idx, (ny, nx))
            maps['tau_center_1'][yi_arr[good], xi_arr[good]] = tau_amp_ns[good]
            maps['width_1'][yi_arr[good], xi_arr[good]] = w_v[good] * 1e9
            maps['alpha_1'][yi_arr[good], xi_arr[good]] = amp_v[good]
            maps['frac_1'][yi_arr[good], xi_arr[good]] = 1.0
            maps['tau_mean_amp'][yi_arr[good], xi_arr[good]] = tau_amp_ns[good]
            maps['tau_mean_int'][yi_arr[good], xi_arr[good]] = tau_int_ns[good]
            maps['chi2_r'][yi_arr[good], xi_arr[good]] = chi2_v[good]
            maps['calibrated_chi2_r'][yi_arr[good], xi_arr[good]] = chi2_cal_v[good]
            maps['tvb_scale'][yi_arr[good], xi_arr[good]] = tvb_v[good]
            return maps
        bg_flat = self._estimate_bg_batch(flat, valid_mask)
        dc_flat = np.maximum(flat_fit - bg_flat[:, None], 0.0)
        dc_valid = dc_flat[valid_idx]
        basis_t = torch.as_tensor(basis,    dtype=torch.float32, device=self.device)
        bb_t = torch.as_tensor(bb_grid,  dtype=torch.float32, device=self.device)
        dc_t = torch.as_tensor(dc_valid, dtype=torch.float32, device=self.device)
        bd_t = dc_t @ basis_t.T
        dc_sq_t = (dc_t ** 2).sum(dim=1)
        costs_t = dc_sq_t[:, None] - torch.clamp(bd_t, min=0.0) ** 2 / bb_t[None, :]
        best_g = costs_t.argmin(dim=1).cpu().numpy()
        bd_np = bd_t.cpu().numpy()
        tau_v = param_pairs[best_g, 0]
        w_v = param_pairs[best_g, 1]
        amp_v = np.maximum(
            bd_np[np.arange(len(valid_idx)), best_g] / bb_grid[best_g].astype(np.float64), 0.0)
        good = amp_v > 0
        tau_amp_ns = tau_v * 1e9
        tau_int_ns = (tau_v + w_v ** 2 / np.maximum(tau_v, 1e-15)) * 1e9
        basis_best = basis[best_g].astype(np.float64)
        model_v = amp_v[:, None] * basis_best + bg_flat[valid_idx, None]
        resid_v = flat_fit[valid_idx].astype(np.float64) - model_v
        chi2_v = (resid_v ** 2 / np.maximum(model_v, 1.0)).sum(axis=1) / distribution_dof(n_fit, 1, False)
        chi2_cal_v = calibrated_chi2(flat_fit[valid_idx], model_v, axis=1)
        yi_arr, xi_arr = np.unravel_index(valid_idx, (ny, nx))
        maps['tau_center_1'][yi_arr[good], xi_arr[good]] = tau_amp_ns[good]
        maps['width_1'][yi_arr[good], xi_arr[good]] = w_v[good] * 1e9
        maps['alpha_1'][yi_arr[good], xi_arr[good]] = amp_v[good]
        maps['frac_1'][yi_arr[good], xi_arr[good]] = 1.0
        maps['tau_mean_amp'][yi_arr[good], xi_arr[good]] = tau_amp_ns[good]
        maps['tau_mean_int'][yi_arr[good], xi_arr[good]] = tau_int_ns[good]
        maps['chi2_r'][yi_arr[good], xi_arr[good]] = chi2_v[good]
        maps['calibrated_chi2_r'][yi_arr[good], xi_arr[good]] = chi2_cal_v[good]
        return maps
