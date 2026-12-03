import time
import os
import threading
import io
import contextlib
import numpy as np
from tqdm import tqdm
tqdm.disable = True
from scipy.optimize import least_squares, differential_evolution, nnls
from scipy.stats.distributions import chi2 as chi2_dist
from ..FLIM.irf_tools import build_full_irf
from ..FLIM.fit_tools import (TAU_FIT_UNIT_S, estimate_bg, find_fit_start, find_fit_end, _build_bounds,
                              _pack_p0, coates_pileup_correction, bins_from_ns, build_fit_idx,
                              find_tail_fit_start, _build_bounds_tail, _pack_p0_tail,
                              calibrated_chi2, calibrated_from_terms, distribution_dof,
                              fit_uncertainties, propagate_uncertainty, uncertainty_warnings,
                              fast_component_warnings)
from ..FLIM.models import (reconvolution_model, _DECost, _DECostLogTau,
                           _DECostPoisson, _DECostPoissonLogTau,
                           dist_reconvolution_model, build_dist_basis_grid,
                           _DECostDist, _DECostDistLogParam,
                           _DECostDistPoisson, _DECostDistPoissonLogParam,
                           tail_model, tail_basis, unpack_tail_params, period_grid_bins, periodic_gain,
                           _DECostTail, _DECostTailLogTau,
                           _DECostTailPoisson, _DECostTailPoissonLogTau)
from ..FLIM.fit_tools import (_build_bounds_dist, _pack_p0_dist)
from ..configs import MIN_PHOTONS_PERPIX

_GPU_BACKEND_UNSET = object()
_gpu_backend_cache = _GPU_BACKEND_UNSET
_gpu_backend_lock = threading.Lock()
_GPU_MAX_DIST_STACK_BYTES = 1_000_000_000
_NUMBA_FREE_TAU_BLOCK_BYTES = 1_000_000_000
_FREE_TAU_WARN_PIXELS = 50_000
_TAU_GRID_POINTS = 1600
DEFAULT_BOOTSTRAP = 25
DE_NEAR_BEST_RTOL = 1e-3
FIXED_TAU_HALF_WIDTH = 1e-6
COMPONENT_REL_LIMIT = 0.10

def resolve_n_starts(n_starts, n_exp):
    if n_starts is None:
        return 1
    if int(n_starts) < 1:
        raise ValueError(f'n_starts must be at least 1, got {n_starts!r}')
    return int(n_starts)

def _de_multistart(cost_fn, bounds, n_exp, lo, hi, residuals,
                   de_popsize, de_maxiter, workers, polish, n_starts, seed, vectorized=False):
    n = resolve_n_starts(n_starts, n_exp)
    bounds_log = list(bounds)
    for i in range(n_exp):
        lo_tau, hi_tau = bounds[i]
        bounds_log[i] = (np.log10(lo_tau), np.log10(hi_tau))
    print(f'  Differential evolution: popsize={de_popsize}, '
          f'maxiter={de_maxiter}, workers={workers}'
          + (f', {n} starts from seed {seed}' if n > 1 else ''))
    runs = []
    for k in range(n):
        de_res = differential_evolution(
            cost_fn, bounds=bounds_log,
            maxiter=de_maxiter, popsize=de_popsize,
            workers=1 if vectorized == True else workers, seed=seed + k,
            updating='deferred',
            init='sobol',
            vectorized=vectorized,
            disp=False)
        popt = de_res.x.copy()
        popt[:n_exp] = 10.0 ** popt[:n_exp]
        message = f'DE success={de_res.success}, fun={de_res.fun:.4e}'
        cost = None
        if polish:
            if n == 1:
                print('  Running final LM polish...')
            lo_s = np.asarray(lo, dtype=float).copy()
            hi_s = np.asarray(hi, dtype=float).copy()
            lo_s[:n_exp] = np.log10(lo_s[:n_exp])
            hi_s[:n_exp] = np.log10(hi_s[:n_exp])
            def residuals_log(q):
                p = np.array(q, dtype=float)
                p[:n_exp] = 10.0 ** p[:n_exp]
                return residuals(p)
            q0 = np.array(popt, dtype=float)
            q0[:n_exp] = np.log10(q0[:n_exp])
            eps = 1e-10
            q0 = np.clip(q0, lo_s + eps, hi_s - eps)
            try:
                pol = least_squares(residuals_log, q0, bounds=(lo_s, hi_s),
                                    method='trf', max_nfev=50000,
                                    ftol=1e-13, xtol=1e-13, gtol=1e-13)
                popt = pol.x.copy()
                popt[:n_exp] = 10.0 ** popt[:n_exp]
                cost = float(pol.cost)
                message += f'; polished cost={pol.cost:.4e}'
            except ValueError as e:
                print(f'  Warning: LM polish failed ({e}) - using DE result')
        if n > 1:
            print(f'    Start {k + 1:2d}/{n} (seed {seed + k}): '
                  + (f'polished cost={cost:.6e}' if cost is not None else f'DE cost={de_res.fun:.6e}'))
        runs.append(dict(popt=popt, message=message, cost=cost, de_cost=float(de_res.fun), seed=seed + k))
    key = 'cost' if any(r['cost'] is not None for r in runs) else 'de_cost'
    costs = np.array([np.nan if r[key] is None else r[key] for r in runs], dtype=float)
    best = int(np.nanargmin(costs))
    best_cost = costs[best]
    n_near = int(np.sum(costs - best_cost <= DE_NEAR_BEST_RTOL * abs(best_cost)))
    if n > 1:
        print(f'  Best start: seed {runs[best]['seed']}, {n_near} of {n} starts within '
              f'{DE_NEAR_BEST_RTOL:g} relative cost of it')
    info = dict(n_starts=n, start_costs=[None if np.isnan(c) else float(c) for c in costs],
                start_cost_kind='polished' if key == 'cost' else 'de',
                n_near_best=n_near, seed=runs[best]['seed'])
    return runs[best]['popt'], runs[best]['message'], info

def tau_grid_points():
    override = os.environ.get('FLIMKIT_TAU_GRID_POINTS')
    if override:
        try:
            return max(2, int(override))
        except ValueError:
            pass
    return _TAU_GRID_POINTS

def _init_gpu_backend():
    global _gpu_backend_cache
    if _gpu_backend_cache is not _GPU_BACKEND_UNSET:
        return _gpu_backend_cache
    try:
        from flimkit.GPU import get_backend
        _gpu_backend_cache = get_backend()
    except Exception:
        _gpu_backend_cache = None
    return _gpu_backend_cache

def warmup_gpu_backend():
    import threading
    global _gpu_backend_cache
    if _gpu_backend_cache is not _GPU_BACKEND_UNSET:
        return
    def _warmup():
        global _gpu_backend_cache
        if _gpu_backend_cache is not _GPU_BACKEND_UNSET:
            return
        with _gpu_backend_lock:
            _init_gpu_backend()
    threading.Thread(target=_warmup, daemon=True).start()

def _summed_cost_on_backend(*args, **kwargs):
    # the backend's whole-population DE cost, or None; waits for the backend, as the
    # DE is the summed fit's only use of it
    from ..GPU._base import GPUBackend
    with _gpu_backend_lock:
        backend = _init_gpu_backend()
    while backend is not None:
        fn = getattr(type(backend), 'summed_de_cost', None)
        if fn is not None and fn is not GPUBackend.summed_de_cost:
            try:
                cost = backend.summed_de_cost(*args, **kwargs)
            except NotImplementedError:
                cost = None
            if cost is not None:
                print(f'  DE cost on {backend!r}, one call per generation')
                return cost
        fallback = getattr(backend, 'fallback_backend', None)
        backend = fallback if fallback is not backend else None
    return None

def _backend_call(backend, method, *args, use_fallback=True, **kwargs):
    fn = getattr(backend, method, None)
    maps = None
    if fn is None:
        print(f'  [per-pixel] {backend!r} has no {method}, using the next path')
    else:
        try:
            maps = fn(*args, **kwargs)
        except NotImplementedError:
            print(f'  [per-pixel] {backend!r} does not implement {method}, using the next path')
        else:
            if maps is None:
                print(f'  [per-pixel] {backend!r} declined {method}, using the next path')
    fallback = getattr(backend, 'fallback_backend', None)
    if maps is None and use_fallback and fallback is not None and fallback is not backend:
        return _backend_call(fallback, method, *args, **kwargs)
    return maps

def fit_summed(decay, tcspc_res, n_bins, irf_prompt,
               has_tail, fit_bg, fit_sigma,
               n_exp, tau_min_ns, tau_max_ns,
               optimizer='de', n_restarts=8,
               de_popsize=15, de_maxiter=1000,
               workers=-1, polish=True,
               cost_function='poisson',
               sigma_max=3.0,
               irf_shift_bins=2,
               tvb_profile=None, fit_tvb=False,
               fit_start_ns=None, fit_end_ns=None, exclude_ns=None,
               n_sync=None, bootstrap=0, n_starts=None, seed=42, rep_period_ns=None,
               fixed_taus_ns=None):
    warmup_gpu_backend()
    rep_period_s = rep_period_ns * 1e-9 if rep_period_ns else None
    tau_min = tau_min_ns * 1e-9
    tau_max = tau_max_ns * 1e-9
    if cost_function not in ('chi2', 'poisson'):
        raise ValueError(f'Unknown cost_function: {cost_function!r}')
    decay_work = decay.astype(float)    
    if decay_work.max() == 0:
        raise ValueError('Decay has zero maximum - cannot fit.')
    scale = 1.0
    peak_bin = int(np.argmax(decay_work))
    bg_init = estimate_bg(decay_work, peak_bin)
    bg_fixed = bg_init if not fit_bg else 0.0
    fit_end = find_fit_end(decay_work, peak_bin, tau_max, tcspc_res, n_bins)
    standard_fit_end = int(round(44.9455 / (tcspc_res * 1e9)))
    fit_end = min(fit_end, standard_fit_end)
    fit_start = find_fit_start(decay_work, irf_prompt, tcspc_res)
    fit_start = max(0, min(fit_start, fit_end - 10))
    if fit_end_ns is not None:
        fit_end = min(n_bins, bins_from_ns(fit_end_ns, tcspc_res))
    if fit_start_ns is not None:
        fit_start = max(0, min(bins_from_ns(fit_start_ns, tcspc_res), fit_end - 2))
    exclude_bins = [(bins_from_ns(lo, tcspc_res), bins_from_ns(hi, tcspc_res))
                    for lo, hi in (exclude_ns or [])]
    fit_idx = build_fit_idx(fit_start, fit_end, n_bins, exclude_bins)
    bg_upper = max(bg_init * 2.0, bg_init + 10.0)
    if fit_tvb and tvb_profile is None:
        raise ValueError('fit_tvb=True requires a tvb_profile.')
    tvb_init = float(bg_init * n_bins) if fit_tvb else 0.0
    tvb_upper = float(decay_work.sum()) if fit_tvb else None
    if fit_tvb:
        print(f'  TVB: free scale on measured profile, init={tvb_init:.1f}, upper={tvb_upper:.1f}')
    print(f'  Cost function: {cost_function}')
    print(f'  bg initial guess = {bg_init:.3f} cts/bin'
          f', upper bound = {bg_upper:.3f} '
          f"({'free param' if fit_bg else 'fixed'})")
    print(f"  σ broadening: {'free param (σ≤' + f'{sigma_max:.1f})' if fit_sigma else 'fixed at 0'}")
    print(f'  Fit window: bins {fit_start}-{fit_end} '
          f'({fit_start*tcspc_res*1e9:.2f}-{fit_end*tcspc_res*1e9:.2f} ns), '
          f'{len(fit_idx)} bins fitted'
          f"{' (user-set)' if (fit_start_ns is not None or fit_end_ns is not None) else ' (auto)'}")
    if exclude_bins:
        for (lo_b, hi_b), (lo_n, hi_n) in zip(exclude_bins, exclude_ns):
            print(f'    Excluded: bins {lo_b}-{hi_b} ({lo_n:.2f}-{hi_n:.2f} ns)')
    if n_sync:
        print(f'  Pile-up: in forward model (N_sync={n_sync:,}), data left raw')
    if rep_period_s:
        print(f'  Incomplete decay: periodic model, pulse period {rep_period_ns:.3f} ns')
    lo, hi = _build_bounds(n_exp, tau_min, tau_max, decay_work.max(),
                             has_tail, fit_bg, fit_sigma,
                             bg_init=bg_init, bg_upper=bg_upper,
                             sigma_max=sigma_max, irf_shift_bins=irf_shift_bins,
                             fit_tvb=fit_tvb, tvb_init=tvb_init, tvb_upper=tvb_upper)
    if fixed_taus_ns is not None:
        fixed = np.asarray(fixed_taus_ns, dtype=float) * 1e-9
        if fixed.shape != (n_exp,):
            raise ValueError(f'fixed_taus_ns needs {n_exp} lifetimes, got {len(fixed)}')
        lo = np.asarray(lo, dtype=float).copy()
        hi = np.asarray(hi, dtype=float).copy()
        lo[:n_exp] = fixed * (1.0 - FIXED_TAU_HALF_WIDTH)
        hi[:n_exp] = fixed * (1.0 + FIXED_TAU_HALF_WIDTH)
        print('  Lifetimes fixed at ' + ', '.join(f'{x * 1e9:.4g}' for x in fixed) + ' ns, fitting the amplitudes')
    bounds = list(zip(lo, hi))
    if cost_function == 'chi2':
        weights = np.sqrt(np.maximum(decay_work[fit_idx], 1.0))
        def residuals(params):
            model_vals = reconvolution_model(
                params, tcspc_res, n_bins, irf_prompt,
                n_exp, bg_fixed, has_tail, fit_bg, fit_sigma,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                rep_period_s=rep_period_s)
            return (model_vals[fit_idx]
                    - decay_work[fit_idx]) / weights
    else:
        def residuals(params):
            model_vals = reconvolution_model(
                params, tcspc_res, n_bins, irf_prompt,
                n_exp, bg_fixed, has_tail, fit_bg, fit_sigma,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                rep_period_s=rep_period_s)
            n = decay_work[fit_idx]
            m = np.maximum(model_vals[fit_idx], 1e-10)
            dev = m - n
            pos = n > 0
            dev[pos] += n[pos] * np.log(n[pos] / m[pos])
            dev = np.maximum(dev, 0.0)       
            r = np.sqrt(2.0 * dev)
            r[m < n] *= -1                   
            return r
    multistart = {}
    if optimizer == 'lm_multistart':
        n_log = n_exp
        lo_scaled = np.asarray(lo, dtype=float).copy()
        hi_scaled = np.asarray(hi, dtype=float).copy()
        lo_scaled[:n_log] = np.log10(lo_scaled[:n_log])
        hi_scaled[:n_log] = np.log10(hi_scaled[:n_log])
        def to_scaled(params):
            scaled = np.asarray(params, dtype=float).copy()
            scaled[:n_log] = np.log10(scaled[:n_log])
            return scaled
        def from_scaled(params):
            linear = np.asarray(params, dtype=float).copy()
            linear[:n_log] = 10.0 ** linear[:n_log]
            return linear
        def residuals_scaled(params):
            return residuals(from_scaled(params))
        rng = np.random.default_rng(42)
        best_res = None
        best_cost = np.inf
        for i in range(n_restarts + 1):
            tau_ov = None if i == 0 else np.sort(
                np.exp(rng.uniform(np.log(tau_min*1.001),
                                   np.log(tau_max*0.999), n_exp)))
            p0 = _pack_p0(n_exp, tau_min, tau_max, float(decay_work.max()),
                          has_tail, fit_bg, fit_sigma, bg_init,
                          tau_override=tau_ov, fit_tvb=fit_tvb, tvb_init=tvb_init)
            try:
                x0 = np.clip(to_scaled(p0), lo_scaled + 1e-12 * np.abs(lo_scaled), hi_scaled - 1e-12 * np.abs(hi_scaled))
                res = least_squares(residuals_scaled, x0,
                                    bounds=(lo_scaled, hi_scaled), method='trf',
                                    max_nfev=50000,
                                    ftol=1e-13, xtol=1e-13, gtol=1e-13)
            except Exception as exc:
                print(f'    Restart {i:2d}: failed ({exc})')
                continue
            tag = 'log-spaced' if i == 0 else 'random    '
            if res.cost < best_cost:
                best_cost = res.cost
                best_res = res
                print(f'    Restart {i:2d} ({tag}): cost={res.cost:.4e}  ← best')
            else:
                print(f'    Restart {i:2d} ({tag}): cost={res.cost:.4e}')
        if best_res is None:
            raise RuntimeError('All restarts failed.')
        popt_work = from_scaled(best_res.x)
        message = best_res.message
    elif optimizer == 'de':
        cost_fn = _summed_cost_on_backend(
            decay_work, irf_prompt, fit_idx, tcspc_res, n_bins, n_exp, bg_fixed,
            has_tail, fit_bg, fit_sigma, cost_function=cost_function,
            weights=weights if cost_function == 'chi2' else None,
            tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync, rep_period_s=rep_period_s)
        vectorized = cost_fn is not None
        if vectorized == False and cost_function == 'poisson':
            cost_fn = _DECostPoissonLogTau(
                tcspc_res, n_bins, irf_prompt, n_exp, bg_fixed,
                has_tail, fit_bg, fit_sigma,
                fit_idx, decay_work,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                rep_period_s=rep_period_s)
        elif vectorized == False:
            cost_fn = _DECostLogTau(
                tcspc_res, n_bins, irf_prompt, n_exp, bg_fixed,
                has_tail, fit_bg, fit_sigma,
                fit_idx, decay_work, weights,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                rep_period_s=rep_period_s)
        popt_work, message, multistart = _de_multistart(
            cost_fn, bounds, n_exp, lo, hi, residuals,
            de_popsize, de_maxiter, workers, polish, n_starts, seed, vectorized=vectorized)
    else:
        raise ValueError(f'Unknown optimizer: {optimizer!r}')
    popt_original = popt_work.copy()
    summary = _make_summary(popt_original, decay, tcspc_res, n_bins, irf_prompt,
                            n_exp, bg_fixed, has_tail, fit_bg, fit_sigma,
                            fit_idx, message, tvb_profile=tvb_profile,
                            fit_tvb=fit_tvb, n_sync=n_sync, lo=lo, hi=hi,
                            rep_period_s=rep_period_s)
    summary.update(multistart)
    summary['fixed_taus'] = fixed_taus_ns is not None
    if bootstrap and bootstrap > 1:
        samples, failed = _bootstrap_samples(
            lambda d: fit_summed(d, tcspc_res, n_bins, irf_prompt, has_tail, fit_bg, fit_sigma,
                                 n_exp, tau_min_ns, tau_max_ns, optimizer=optimizer,
                                 n_restarts=n_restarts, de_popsize=de_popsize, de_maxiter=de_maxiter,
                                 workers=workers, polish=polish, cost_function=cost_function,
                                 sigma_max=sigma_max, irf_shift_bins=irf_shift_bins,
                                 tvb_profile=tvb_profile, fit_tvb=fit_tvb, exclude_ns=exclude_ns,
                                 n_sync=n_sync, n_starts=1, seed=seed, rep_period_ns=rep_period_ns,
                                 fixed_taus_ns=fixed_taus_ns,
                                 **_window_ns(summary)),
            decay, bootstrap)
        summary.update(_bootstrap_fields(summary, samples, failed))
    _components_note(summary, n_exp)
    return popt_original, summary

def _components_note(summary, n_exp, tau_key='taus_ns'):
    if n_exp < 2 or summary.get('fixed_taus') == True:
        return
    err = summary.get(tau_key + '_boot_err', summary.get(tau_key + '_err'))
    if err is None:
        return
    taus = np.atleast_1d(np.asarray(summary[tau_key], dtype=float))
    rel = np.atleast_1d(np.asarray(err, dtype=float)) / taus
    resolved = bool(np.all(np.isfinite(rel) & (rel <= COMPONENT_REL_LIMIT)))
    summary['components_resolved'] = resolved
    if resolved == False:
        t_int = summary.get('tau_mean_int_ns')
        e_int = summary.get('tau_mean_int_ns_boot_err', summary.get('tau_mean_int_ns_err'))
        head = (f'{t_int:.3f} ± {e_int:.3f} ns' if e_int is not None and np.isfinite(e_int)
                else f'{t_int:.3f} ns')
        note = (f'The {n_exp} components are not resolved at this photon count: at least one lifetime '
                f'is uncertain by more than {100 * COMPONENT_REL_LIMIT:.0f}%. Report the mean lifetimes '
                f'(intensity-weighted {head}), or fix the lifetimes from a fit with more photons.')
        summary['uncertainty_warnings'] = [note] + list(summary.get('uncertainty_warnings') or [])

def _bootstrap_samples(refit, decay, n):
    rng = np.random.default_rng(20260929)
    samples = []
    failed = 0
    t0 = time.time()
    print(f'  Bootstrap: refitting {n} resampled copies of the decay...')
    for i in range(int(n)):
        resampled = rng.poisson(np.maximum(np.asarray(decay, dtype=float), 0.0)).astype(float)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                samples.append(refit(resampled)[1])
        except Exception:
            failed += 1
    print(f'  Bootstrap: {len(samples)} refits in {time.time() - t0:.1f} s'
          + (f', {failed} failed' if failed else ''))
    return samples, failed

def _bootstrap_fields(summary, samples, failed, tau_key='taus_ns'):
    out = dict(n_bootstrap=len(samples), bootstrap_failed=failed)
    if len(samples) < 2:
        return out
    taus = np.array([np.atleast_1d(s[tau_key]) for s in samples], dtype=float)
    out[tau_key + '_boot_err'] = taus.std(axis=0, ddof=1)
    out[tau_key + '_boot_lo'] = np.percentile(taus, 16, axis=0)
    out[tau_key + '_boot_hi'] = np.percentile(taus, 84, axis=0)
    fracs = np.array([np.atleast_1d(s['fractions']) for s in samples], dtype=float)
    out['fractions_boot_err'] = fracs.std(axis=0, ddof=1)
    for key in ('tau_mean_amp_ns', 'tau_mean_int_ns'):
        vals = np.array([s[key] for s in samples if key in s], dtype=float)
        if vals.size > 1:
            out[key + '_boot_err'] = float(vals.std(ddof=1))
    if taus.shape[1] > 1:
        with np.errstate(invalid='ignore', divide='ignore'):
            corr = np.corrcoef(taus.T)
    else:
        corr = np.ones((1, 1))
    out['tau_corr_boot'] = corr
    out['uncertainty_warnings'] = (uncertainty_warnings(summary[tau_key], out[tau_key + '_boot_err'], corr)
                                   + list(summary.get('fit_warnings', [])))
    return out

def _window_ns(summary):
    lo, hi = summary['fit_window_ns']
    return dict(fit_start_ns=lo, fit_end_ns=hi)

def _uncertainty_fields(model_fn, popt, fit_idx, lo, hi, n, tau_start, amp_start, order, extras, prefix='taus_ns'):
    try:
        unc = fit_uncertainties(model_fn, popt, fit_idx, lo, hi)
    except Exception as exc:
        print(f'  Parameter uncertainties unavailable: {exc}')
        return dict(uncertainty_error=str(exc))
    err = unc['stderr']
    t_idx = np.arange(tau_start, tau_start + n)[order]
    a_idx = np.arange(amp_start, amp_start + n)[order]
    def tau_mean_amp(q):
        a = q[a_idx]
        return float(np.dot(a, q[t_idx]) / a.sum()) * 1e9
    def tau_mean_int(q):
        a = q[a_idx]
        return float(np.dot(a, q[t_idx] ** 2) / np.dot(a, q[t_idx])) * 1e9
    fractions_err = np.array([propagate_uncertainty(lambda q, i=i: q[a_idx[i]] / q[a_idx].sum(), popt, unc)
                              for i in range(n)])
    taus_err_ns = err[t_idx] * 1e9
    tau_corr = unc['corr'][np.ix_(t_idx, t_idx)]
    taus_ns = np.asarray(popt, dtype=float)[t_idx] * 1e9
    out = {
        prefix + '_err': taus_err_ns,
        'amps_err': err[a_idx],
        'fractions_err': fractions_err,
        'tau_corr': tau_corr,
        'uncertainty_warnings': uncertainty_warnings(taus_ns, taus_err_ns, tau_corr),
    }
    if prefix == 'taus_ns':
        out['tau_mean_amp_ns_err'] = propagate_uncertainty(tau_mean_amp, popt, unc)
        out['tau_mean_int_ns_err'] = propagate_uncertainty(tau_mean_int, popt, unc)
    for key, (j, factor) in extras.items():
        out[key] = err[j] * factor if np.ndim(j) else float(err[j] * factor)
    return out

def _make_summary(popt, decay, tcspc_res, n_bins, irf_prompt,
                  n_exp, bg_fixed, has_tail, fit_bg, fit_sigma,
                  fit_idx, message=None,
                  tvb_profile=None, fit_tvb=False, n_sync=None, lo=None, hi=None,
                  rep_period_s=None):
    fit_start = int(fit_idx[0])
    fit_end = int(fit_idx[-1]) + 1
    taus = popt[:n_exp]
    amps = popt[n_exp:2*n_exp]
    order = np.argsort(-taus)
    taus = taus[order]
    amps = amps[order]
    idx = 2 * n_exp
    shift = popt[idx]; idx += 1
    if fit_sigma:
        sigma = popt[idx]; idx += 1
    else:
        sigma = 0.0
    if fit_bg:
        bg_fit = popt[idx]; idx += 1
    else:
        bg_fit = bg_fixed
    if fit_tvb:
        tvb_scale = popt[idx]; idx += 1
    else:
        tvb_scale = 0.0
    if has_tail:
        tail_amp = popt[idx]
        tail_tau = popt[idx + 1]
    else:
        tail_amp = tail_tau = 0.0
    model = reconvolution_model(popt, tcspc_res, n_bins, irf_prompt,
                                   n_exp, bg_fixed, has_tail, fit_bg, fit_sigma,
                                   tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                                   rep_period_s=rep_period_s)
    d_win = decay[fit_idx].astype(float)
    m_win = model[fit_idx]
    sigma_w = np.sqrt(np.maximum(d_win, 1.0))
    chi2 = float(np.sum(((d_win - m_win) / sigma_w)**2))
    dof = max(len(fit_idx) - len(popt), 1)
    rchi2 = chi2 / dof
    p_val = float(1 - chi2_dist.cdf(chi2, df=dof))
    resid = (decay - model) / np.sqrt(np.maximum(model, 1.0))
    sigma_p = np.sqrt(np.maximum(m_win, 1.0))
    chi2_p = float(np.sum(((d_win - m_win) / sigma_p)**2))
    rchi2_p = chi2_p / dof
    calibrated_chi2_p = calibrated_chi2(d_win, m_win)
    peak_bin_loc = int(fit_idx[np.argmax(decay[fit_idx])])
    tail_start = peak_bin_loc + max(1, int(0.05 * (fit_end - peak_bin_loc)))
    tail_idx = fit_idx[fit_idx >= tail_start]
    d_tail = decay[tail_idx].astype(float)
    m_tail = model[tail_idx]
    sw_tail = np.sqrt(np.maximum(d_tail, 1.0))
    chi2_tail = float(np.sum(((d_tail - m_tail) / sw_tail)**2))
    dof_tail = max(len(tail_idx) - len(popt), 1)
    rchi2_tail = chi2_tail / dof_tail
    sp_tail = np.sqrt(np.maximum(m_tail, 1.0))
    chi2_tail_p = float(np.sum(((d_tail - m_tail) / sp_tail)**2))
    rchi2_tail_p = chi2_tail_p / dof_tail
    calibrated_chi2_tail_p = calibrated_chi2(d_tail, m_tail)
    rise_idx = fit_idx[fit_idx < tail_start]
    m_rise = model[rise_idx]
    rise_chi2_p = (float(np.mean((decay[rise_idx] - m_rise) ** 2 / np.maximum(m_rise, 1.0)))
                   if len(rise_idx) else float('nan'))
    amp_sum = amps.sum() if amps.sum() > 0 else 1.0
    fracs = amps / amp_sum
    tau_amp = float(np.dot(fracs, taus))
    tau_int = float(np.dot(amps, taus**2) / np.dot(amps, taus))
    above = np.where(irf_prompt >= irf_prompt.max() / 2)[0]
    fwhm_pr = (above[-1] - above[0]) if len(above) > 1 else 1
    fwhm_eff = np.sqrt(fwhm_pr**2 + (2.3548 * sigma)**2) * tcspc_res * 1e9
    extras = {'irf_shift_bins_err': (2 * n_exp, 1.0)}
    if fit_bg:
        extras['bg_fit_err'] = (2 * n_exp + 1 + int(fit_sigma), 1.0)
    unc = _uncertainty_fields(
        lambda q: reconvolution_model(q, tcspc_res, n_bins, irf_prompt, n_exp, bg_fixed, has_tail,
                                      fit_bg, fit_sigma, tvb_profile=tvb_profile, fit_tvb=fit_tvb,
                                      n_sync=n_sync, rep_period_s=rep_period_s),
        popt, fit_idx, lo, hi, n_exp, 0, n_exp, order, extras)
    fit_warnings = fast_component_warnings(taus * 1e9, fracs, fwhm_eff)
    unc['uncertainty_warnings'] = list(unc.get('uncertainty_warnings', [])) + fit_warnings
    return dict(
        tcspc_res = tcspc_res,
        taus_ns = taus * 1e9,
        amps = amps,
        fractions = fracs,
        bg_fit = bg_fit,
        tvb_scale = tvb_scale,
        tau_mean_amp_ns = tau_amp * 1e9,
        tau_mean_int_ns = tau_int * 1e9,
        chi2 = chi2,
        reduced_chi2 = rchi2,
        reduced_chi2_tail = rchi2_tail,
        chi2_pearson = chi2_p,
        reduced_chi2_pearson = rchi2_p,
        reduced_chi2_tail_pearson = rchi2_tail_p,
        calibrated_chi2_pearson = calibrated_chi2_p,
        calibrated_chi2_tail_pearson = calibrated_chi2_tail_p,
        rise_chi2_per_bin_pearson = rise_chi2_p,
        fit_warnings = fit_warnings,
        rep_period_ns = rep_period_s * 1e9 if rep_period_s else None,
        tail_start_bin = tail_start,
        p_val = p_val,
        dof = dof,
        fit_window_bins = (fit_start, fit_end),
        fit_window_ns = (fit_start*tcspc_res*1e9, fit_end*tcspc_res*1e9),
        fit_idx = fit_idx,
        irf_shift_bins = shift,
        irf_sigma_bins = sigma,
        irf_fwhm_eff_ns = fwhm_eff,
        tail_amp = tail_amp,
        tail_tau_ns = tail_tau * tcspc_res * 1e9,
        model = model,
        residuals = resid,
        optimizer_msg = message,
        **unc,
    )

def _basis_rows(taus, t_axis, tcspc_res, n_bins, tail, irf_fft=None, t0=0.0, rep_period_s=None):
    if tail:
        return tail_basis(tcspc_res, n_bins, taus, t0, rep_period_s)
    if rep_period_s:
        n_grid = period_grid_bins(rep_period_s, tcspc_res, n_bins)
        irf_g = np.fft.fft(np.pad(np.real(np.fft.ifft(irf_fft)), (0, n_grid - n_bins)))
        t_g = np.arange(n_grid, dtype=float) * tcspc_res
        gain = periodic_gain(taus, rep_period_s)
        return np.array([np.real(np.fft.ifft(np.fft.fft(g * np.exp(-t_g / max(tau, 1e-15))) * irf_g))[:n_bins]
                         for tau, g in zip(taus, gain)])
    basis = np.stack([np.exp(-t_axis / max(tau, 1e-15)) for tau in taus])
    return np.array([np.real(np.fft.ifft(np.fft.fft(b) * irf_fft)) for b in basis])

def fit_summed_tail(decay, tcspc_res, n_bins,
                    fit_bg, n_exp, tau_min_ns, tau_max_ns,
                    fit_t0=False, t0_range_bins=5.0,
                    optimizer='de', n_restarts=8,
                    de_popsize=15, de_maxiter=1000,
                    workers=-1, polish=True,
                    cost_function='poisson',
                    tvb_profile=None, fit_tvb=False,
                    fit_start_ns=None, fit_end_ns=None, exclude_ns=None,
                    n_sync=None, bootstrap=0, n_starts=None, seed=42, rep_period_ns=None):
    rep_period_s = rep_period_ns * 1e-9 if rep_period_ns else None
    tau_min = tau_min_ns * 1e-9
    tau_max = tau_max_ns * 1e-9
    if cost_function not in ('chi2', 'poisson'):
        raise ValueError(f'Unknown cost_function: {cost_function!r}')
    decay_work = decay.astype(float)
    if decay_work.max() == 0:
        raise ValueError('Decay has zero maximum - cannot fit.')
    peak_bin = int(np.argmax(decay_work))
    bg_init = estimate_bg(decay_work, peak_bin)
    bg_fixed = bg_init if not fit_bg else 0.0
    t0_fixed = peak_bin * tcspc_res
    t0_range = float(t0_range_bins) * tcspc_res
    fit_end = find_fit_end(decay_work, peak_bin, tau_max, tcspc_res, n_bins)
    standard_fit_end = int(round(44.9455 / (tcspc_res * 1e9)))
    fit_end = min(fit_end, standard_fit_end)
    fit_start = find_tail_fit_start(decay_work, peak_bin, n_bins)
    fit_start = max(0, min(fit_start, fit_end - 10))
    if fit_end_ns is not None:
        fit_end = min(n_bins, bins_from_ns(fit_end_ns, tcspc_res))
    if fit_start_ns is not None:
        fit_start = max(0, min(bins_from_ns(fit_start_ns, tcspc_res), fit_end - 2))
    exclude_bins = [(bins_from_ns(lo, tcspc_res), bins_from_ns(hi, tcspc_res))
                    for lo, hi in (exclude_ns or [])]
    fit_idx = build_fit_idx(fit_start, fit_end, n_bins, exclude_bins)
    bg_upper = max(bg_init * 2.0, bg_init + 10.0)
    if fit_tvb and tvb_profile is None:
        raise ValueError('fit_tvb=True requires a tvb_profile.')
    tvb_init = float(bg_init * n_bins) if fit_tvb else 0.0
    tvb_upper = float(decay_work.sum()) if fit_tvb else None
    if fit_tvb:
        print(f'  TVB: free scale on measured profile, init={tvb_init:.1f}, upper={tvb_upper:.1f}')
    print(f'  Cost function: {cost_function}')
    print(f'  Tail fit: no IRF used, no reconvolution')
    print(f'  t0 = {t0_fixed*1e9:.3f} ns (decay peak, bin {peak_bin})'
          f"{f', free within ±{t0_range_bins:.0f} bins' if fit_t0 else ', fixed'}")
    print(f'  bg initial guess = {bg_init:.3f} cts/bin'
          f', upper bound = {bg_upper:.3f} '
          f"({'free param' if fit_bg else 'fixed'})")
    print(f'  Fit window: bins {fit_start}-{fit_end} '
          f'({fit_start*tcspc_res*1e9:.2f}-{fit_end*tcspc_res*1e9:.2f} ns), '
          f'{len(fit_idx)} bins fitted'
          f"{' (user-set)' if (fit_start_ns is not None or fit_end_ns is not None) else ' (auto)'}")
    if exclude_bins:
        for (lo_b, hi_b), (lo_n, hi_n) in zip(exclude_bins, exclude_ns):
            print(f'    Excluded: bins {lo_b}-{hi_b} ({lo_n:.2f}-{hi_n:.2f} ns)')
    if n_sync:
        print(f'  Pile-up: in forward model (N_sync={n_sync:,}), data left raw')
    lo, hi = _build_bounds_tail(n_exp, tau_min, tau_max, decay_work.max(), fit_bg,
                                bg_init=bg_init, bg_upper=bg_upper,
                                fit_t0=fit_t0, t0_init=t0_fixed, t0_range=t0_range,
                                fit_tvb=fit_tvb, tvb_init=tvb_init, tvb_upper=tvb_upper)
    bounds = list(zip(lo, hi))
    def _model_of(params):
        return tail_model(params, tcspc_res, n_bins, n_exp, bg_fixed, fit_bg,
                          fit_t0=fit_t0, t0_fixed=t0_fixed,
                          tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                          rep_period_s=rep_period_s)
    if cost_function == 'chi2':
        weights = np.sqrt(np.maximum(decay_work[fit_idx], 1.0))
        def residuals(params):
            model_vals = _model_of(params)
            return (model_vals[fit_idx] - decay_work[fit_idx]) / weights
    else:
        def residuals(params):
            model_vals = _model_of(params)
            n = decay_work[fit_idx]
            m = np.maximum(model_vals[fit_idx], 1e-10)
            dev = m - n
            pos = n > 0
            dev[pos] += n[pos] * np.log(n[pos] / m[pos])
            dev = np.maximum(dev, 0.0)
            r = np.sqrt(2.0 * dev)
            r[m < n] *= -1
            return r
    multistart = {}
    if optimizer == 'lm_multistart':
        rng = np.random.default_rng(42)
        best_res = None
        best_cost = np.inf
        for i in range(n_restarts + 1):
            tau_ov = None if i == 0 else np.sort(
                np.exp(rng.uniform(np.log(tau_min*1.001),
                                   np.log(tau_max*0.999), n_exp)))
            p0 = _pack_p0_tail(n_exp, tau_min, tau_max, float(decay_work.max()),
                               fit_bg, bg_init, tau_override=tau_ov,
                               fit_t0=fit_t0, t0_init=t0_fixed,
                               fit_tvb=fit_tvb, tvb_init=tvb_init)
            try:
                res = least_squares(residuals, p0, bounds=(lo, hi), method='trf',
                                    max_nfev=50000,
                                    ftol=1e-13, xtol=1e-13, gtol=1e-13)
            except Exception as exc:
                print(f'    Restart {i:2d}: failed ({exc})')
                continue
            tag = 'log-spaced' if i == 0 else 'random    '
            if res.cost < best_cost:
                best_cost = res.cost
                best_res = res
                print(f'    Restart {i:2d} ({tag}): cost={res.cost:.4e}  ← best')
            else:
                print(f'    Restart {i:2d} ({tag}): cost={res.cost:.4e}')
        if best_res is None:
            raise RuntimeError('All restarts failed.')
        popt_work = best_res.x
        message = best_res.message
    elif optimizer == 'de':
        if cost_function == 'poisson':
            cost_fn = _DECostTailPoissonLogTau(
                tcspc_res, n_bins, n_exp, bg_fixed, fit_bg,
                fit_idx, decay_work,
                fit_t0=fit_t0, t0_fixed=t0_fixed,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                rep_period_s=rep_period_s)
        else:
            cost_fn = _DECostTailLogTau(
                tcspc_res, n_bins, n_exp, bg_fixed, fit_bg,
                fit_idx, decay_work, weights,
                fit_t0=fit_t0, t0_fixed=t0_fixed,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                rep_period_s=rep_period_s)
        popt_work, message, multistart = _de_multistart(
            cost_fn, bounds, n_exp, lo, hi, residuals,
            de_popsize, de_maxiter, workers, polish, n_starts, seed)
    else:
        raise ValueError(f'Unknown optimizer: {optimizer!r}')
    summary = _make_summary_tail(popt_work, decay, tcspc_res, n_bins,
                                 n_exp, bg_fixed, fit_bg, fit_idx, message,
                                 fit_t0=fit_t0, t0_fixed=t0_fixed,
                                 tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                                 lo=lo, hi=hi, rep_period_s=rep_period_s)
    summary.update(multistart)
    if bootstrap and bootstrap > 1:
        samples, failed = _bootstrap_samples(
            lambda d: fit_summed_tail(d, tcspc_res, n_bins, fit_bg, n_exp, tau_min_ns, tau_max_ns,
                                      fit_t0=fit_t0, t0_range_bins=t0_range_bins, optimizer=optimizer,
                                      n_restarts=n_restarts, de_popsize=de_popsize,
                                      de_maxiter=de_maxiter, workers=workers, polish=polish,
                                      cost_function=cost_function, tvb_profile=tvb_profile,
                                      fit_tvb=fit_tvb, exclude_ns=exclude_ns, n_sync=n_sync,
                                      n_starts=1, seed=seed, rep_period_ns=rep_period_ns,
                                      **_window_ns(summary)),
            decay, bootstrap)
        summary.update(_bootstrap_fields(summary, samples, failed))
    _components_note(summary, n_exp)
    return popt_work, summary

def _make_summary_tail(popt, decay, tcspc_res, n_bins,
                       n_exp, bg_fixed, fit_bg, fit_idx, message=None,
                       fit_t0=False, t0_fixed=0.0,
                       tvb_profile=None, fit_tvb=False, n_sync=None, lo=None, hi=None,
                       rep_period_s=None):
    fit_start = int(fit_idx[0])
    fit_end = int(fit_idx[-1]) + 1
    taus, amps, t0, bg_fit, tvb_scale = unpack_tail_params(
        popt, n_exp, fit_t0, fit_bg, fit_tvb,
        t0_fixed=t0_fixed, bg_fixed=bg_fixed)
    order = np.argsort(-taus)
    taus = taus[order]
    amps = amps[order]
    model = tail_model(popt, tcspc_res, n_bins, n_exp, bg_fixed, fit_bg,
                       fit_t0=fit_t0, t0_fixed=t0_fixed,
                       tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                       rep_period_s=rep_period_s)
    d_win = decay[fit_idx].astype(float)
    m_win = model[fit_idx]
    sigma_w = np.sqrt(np.maximum(d_win, 1.0))
    chi2 = float(np.sum(((d_win - m_win) / sigma_w)**2))
    dof = max(len(fit_idx) - len(popt), 1)
    rchi2 = chi2 / dof
    p_val = float(1 - chi2_dist.cdf(chi2, df=dof))
    resid = (decay - model) / np.sqrt(np.maximum(model, 1.0))
    sigma_p = np.sqrt(np.maximum(m_win, 1.0))
    chi2_p = float(np.sum(((d_win - m_win) / sigma_p)**2))
    rchi2_p = chi2_p / dof
    calibrated_chi2_p = calibrated_chi2(d_win, m_win)
    amp_sum = amps.sum() if amps.sum() > 0 else 1.0
    fracs = amps / amp_sum
    tau_amp = float(np.dot(fracs, taus))
    tau_int = float(np.dot(amps, taus**2) / np.dot(amps, taus))
    intensities = amps * taus / tcspc_res
    i_sum = float(intensities.sum())
    extras = {}
    if fit_t0:
        extras['t0_ns_err'] = (2 * n_exp, 1e9)
    if fit_bg:
        extras['bg_fit_err'] = (2 * n_exp + int(fit_t0), 1.0)
    unc = _uncertainty_fields(
        lambda q: tail_model(q, tcspc_res, n_bins, n_exp, bg_fixed, fit_bg, fit_t0=fit_t0,
                             t0_fixed=t0_fixed, tvb_profile=tvb_profile, fit_tvb=fit_tvb,
                             n_sync=n_sync, rep_period_s=rep_period_s),
        popt, fit_idx, lo, hi, n_exp, 0, n_exp, order, extras)
    return dict(
        fit_model = 'tail',
        rep_period_ns = rep_period_s * 1e9 if rep_period_s else None,
        tcspc_res = tcspc_res,
        taus_ns = taus * 1e9,
        amps = amps,
        fractions = fracs,
        intensities = intensities,
        intensity_fractions = intensities / (i_sum if i_sum > 0 else 1.0),
        i_sum = i_sum,
        a_sum = float(amps.sum()),
        t0_ns = t0 * 1e9,
        bg_fit = bg_fit,
        tvb_scale = tvb_scale,
        tau_mean_amp_ns = tau_amp * 1e9,
        tau_mean_int_ns = tau_int * 1e9,
        chi2 = chi2,
        reduced_chi2 = rchi2,
        reduced_chi2_tail = rchi2,
        chi2_pearson = chi2_p,
        reduced_chi2_pearson = rchi2_p,
        reduced_chi2_tail_pearson = rchi2_p,
        calibrated_chi2_pearson = calibrated_chi2_p,
        calibrated_chi2_tail_pearson = calibrated_chi2_p,
        tail_start_bin = fit_start,
        p_val = p_val,
        dof = dof,
        fit_idx = fit_idx,
        fit_window_bins = (fit_start, fit_end),
        fit_window_ns = (fit_start*tcspc_res*1e9, fit_end*tcspc_res*1e9),
        model = model,
        residuals = resid,
        optimizer_msg = message,
        **unc,
    )

def _numba_free_tau_module(tail, tvb_on, n_sync_model, n_exp):
    if tail == True or tvb_on == True or n_sync_model is not None or n_exp > 3:
        return None
    if os.environ.get('FLIMKIT_NUMBA_FREETAU', '1') == '0':
        return None
    try:
        from . import nb_freetau
    except Exception as e:
        print('  [per-pixel] numba free-tau unavailable (' + type(e).__name__ + '), using scipy')
        return None
    return nb_freetau

def _numba_cuda_module():
    if os.environ.get('FLIMKIT_NUMBA_CUDA', '1') == '0':
        return None
    try:
        from . import nb_freetau_cuda
    except Exception:
        return None
    return nb_freetau_cuda if nb_freetau_cuda.available() == True else None

def _free_tau_numba(nbm, stack, maps, irf_fixed, tcspc_res, n_exp, fit_idx, p0_px, lo_px, hi_px,
                    min_photons, correct_pileup, n_sync_px, progress_callback, use_gpu='auto',
                    max_iter=200, tol=1e-8):
    ny, nx, n_bins = stack.shape
    fit_fn = nbm.fitFreeTau
    px_per_block = 131072
    if use_gpu is not False:
        gpu = _numba_cuda_module()
        if gpu is not None:
            fit_fn = gpu.fitFreeTau
            px_per_block = 262144
    copies = 2 if correct_pileup == True and n_sync_px > 0 else 1
    px_per_budget = _NUMBA_FREE_TAU_BLOCK_BYTES // max(8 * n_bins * copies, 1)
    px_per_block = max(min(px_per_block, px_per_budget), nx, 1)
    print('  [per-pixel] free-tau on the ' + ('GPU (numba.cuda)' if fit_fn is not nbm.fitFreeTau else 'CPU (numba)'))
    dt = tcspc_res / TAU_FIT_UNIT_S
    irf = np.ascontiguousarray(irf_fixed, dtype=np.float64)
    idx = np.ascontiguousarray(fit_idx, dtype=np.int64)
    p0, lo, hi = (np.ascontiguousarray(a, dtype=np.float64) for a in (p0_px, lo_px, hi_px))
    dof = max(len(fit_idx) - 2 * n_exp, 1)
    rows = max(1, px_per_block // max(nx, 1))
    for r0 in range(0, ny, rows):
        r1 = min(ny, r0 + rows)
        block = stack[r0:r1].reshape(-1, n_bins)
        good = np.flatnonzero(block.sum(axis=1) >= min_photons)
        if good.size > 0:
            raw = np.ascontiguousarray(block[good], dtype=np.float64)
            data = raw
            if correct_pileup == True and n_sync_px > 0:
                data = np.array([coates_pileup_correction(raw[k], n_sync_px) for k in range(len(raw))])
            bg = nbm.estimateBgRows(data)
            try:
                p, _, _ = fit_fn(data, raw, bg, irf, idx, dt, p0, lo, hi, max_iter, tol)
            except Exception as e:
                if fit_fn is nbm.fitFreeTau:
                    raise
                print('  [per-pixel] numba.cuda free-tau failed (' + type(e).__name__ + '), using the CPU')
                fit_fn = nbm.fitFreeTau
                p, _, _ = fit_fn(data, raw, bg, irf, idx, dt, p0, lo, hi, max_iter, tol)
            numerator, expected, valid = nbm.chi2Terms(p, data, bg, irf, idx, dt)
            amps = p[:, n_exp:2 * n_exp]
            amp_sum = amps.sum(axis=1)
            ok = (amp_sum > 0) & np.all(np.isfinite(p[:, :2 * n_exp]), axis=1)
            order = np.argsort(p[:, :n_exp], axis=1)
            taus_ns = np.take_along_axis(p[:, :n_exp] * TAU_FIT_UNIT_S, order, 1) * 1e9
            amps = np.take_along_axis(amps, order, 1)
            with np.errstate(divide='ignore', invalid='ignore'):
                fracs = amps / amp_sum[:, None]
                denom = (amps * taus_ns).sum(axis=1)
                tau_int = np.where(denom > 0, (amps * taus_ns ** 2).sum(axis=1) / denom, np.nan)
            tau_amp = (fracs * taus_ns).sum(axis=1)
            calibrated = calibrated_from_terms(numerator, expected, valid)
            yi, xi = np.unravel_index(good[ok], (r1 - r0, nx))
            yi = yi + r0
            maps['tau_mean_int'][yi, xi] = tau_int[ok]
            maps['tau_mean_amp'][yi, xi] = tau_amp[ok]
            maps['chi2_r'][yi, xi] = numerator[ok] / dof
            maps['calibrated_chi2_r'][yi, xi] = calibrated[ok]
            for i in range(n_exp):
                maps['tau_' + str(i + 1)][yi, xi] = taus_ns[ok, i]
                maps['alpha_' + str(i + 1)][yi, xi] = amps[ok, i]
                maps['frac_' + str(i + 1)][yi, xi] = fracs[ok, i]
        if progress_callback is not None:
            progress_callback(r1, ny)

def fit_per_pixel(stack, tcspc_res, n_bins, irf_prompt,
                  has_tail, fit_bg, fit_sigma,
                  global_popt, n_exp,
                  min_photons=MIN_PHOTONS_PERPIX,
                  tau_min_ns=None, tau_max_ns=None,
                  correct_pileup=False, n_sync=None, pileup_in_model=False,
                  bg_in_model=False,
                  fit_idx=None,
                  progress_callback=None,
                  free_tau=False,
                  use_gpu='auto',
                  gpu_backend=None,
                  tvb_profile=None, fit_tvb=False,
                  fit_model='reconv', fit_t0=False, t0_fixed=0.0,
                  estimator='poisson', rep_period_ns=None):
    ny, nx, _ = stack.shape
    rep_period_s = rep_period_ns * 1e-9 if rep_period_ns else None
    _tail = fit_model == 'tail'
    if estimator not in ('poisson', 'nnls'):
        raise ValueError(f'estimator must be poisson or nnls, got {estimator!r}')
    if free_tau:
        n_valid = int((stack.sum(axis=2) >= min_photons).sum())
        if n_valid > _FREE_TAU_WARN_PIXELS:
            print(f'  [!] free-tau per-pixel on {n_valid:,} pixels is slow (iterative fit each); '
                  f'fixed-tau is ~100x faster - untick free-tau or draw a smaller ROI')
    _n_sync_px = 0
    if correct_pileup and pileup_in_model:
        raise ValueError('pick one pile-up route: correct_pileup rescales the measured '
                         'decay, pileup_in_model folds pile-up into the fitted model')
    if pileup_in_model and (not free_tau or n_exp == 1 or _tail):
        raise ValueError('pileup_in_model needs a free-tau reconvolution fit with two '
                         'or more components; the one-exponential and fixed-tau paths '
                         'project onto a precomputed basis, and pile-up is not linear '
                         'in the amplitudes')
    if correct_pileup or pileup_in_model:
        if not n_sync:
            raise ValueError('pile-up correction requested but this file exposes no '
                             'excitation-pulse count (N_sync); Coates is unavailable here')
        _n_sync_px = int(n_sync / max(ny * nx, 1))
        _max_px = float(stack.sum(axis=2).max())
        if _n_sync_px <= _max_px:
            raise ValueError(
                f'pile-up correction needs more pulses than photons per pixel; got '
                f'{_n_sync_px:,} pulses/px vs {_max_px:,.0f} photons in the brightest pixel. '
                f'Check the N_sync reported by the reader.')
    _n_sync_model = _n_sync_px if pileup_in_model else None
    tvb_on = bool(fit_tvb) and tvb_profile is not None
    if _tail:
        taus_fixed, _, t0_px, _bg_tail, _ = unpack_tail_params(
            global_popt, n_exp, fit_t0, fit_bg, fit_tvb, t0_fixed=t0_fixed)
        _bg_summed = _bg_tail if (rep_period_s and fit_bg) else None
        shift = sigma = tamp = 0.0
        ttau = 1.0
        irf_fixed = None
        irf_fft = None
        if fit_idx is None:
            fit_idx = np.arange(int(round(t0_px / tcspc_res)), n_bins, dtype=int)
    else:
        t0_px = 0.0
        idx = 2 * n_exp
        shift = global_popt[idx]; idx += 1
        sigma = global_popt[idx] if fit_sigma else 0.0
        if fit_sigma: idx += 1
        if fit_bg: idx += 1
        tamp = global_popt[idx]     if has_tail else 0.0
        ttau = global_popt[idx + 1] if has_tail else 1.0
        taus_fixed = global_popt[:n_exp]
        _bg_at = 2 * n_exp + 1 + int(fit_sigma)
        _bg_summed = (float(global_popt[_bg_at]) if rep_period_s and fit_bg and len(global_popt) > _bg_at
                      else None)
        irf_fixed = build_full_irf(irf_prompt, shift, sigma, tamp, ttau, n_bins)
        irf_fft = np.fft.fft(irf_fixed)
    bg_global = None
    if rep_period_s and not tvb_on:
        if _bg_summed is None:
            print('  [per-pixel] incomplete decay with a fixed background: the background is '
                  'estimated from the bins before the peak, which also hold the end of the '
                  'previous decay, so fit the background in the summed fit')
        else:
            bg_global = float(_bg_summed) / max(ny * nx, 1)
            print(f'  [per-pixel] incomplete decay: background {bg_global:.4g} counts/bin per pixel, '
                  f'from the summed fit spread evenly over the image')
    fit_idx = np.arange(n_bins) if fit_idx is None else np.asarray(fit_idx, dtype=int)
    _windowed = len(fit_idx) != n_bins
    t_axis = np.arange(n_bins, dtype=float) * tcspc_res
    conv_basis = _basis_rows(taus_fixed, t_axis, tcspc_res, n_bins, _tail,
                             irf_fft=irf_fft, t0=t0_px, rep_period_s=rep_period_s)
    A = conv_basis.T
    A_fit = A[fit_idx]
    if _tail and use_gpu is not False:
        print(f'  [per-pixel] tail fit uses the CPU path; the projection has to be '
              f'restricted to bins past t0')
    if bg_in_model and (_tail or tvb_on or free_tau):
        raise ValueError('bg_in_model applies to the one-exponential scan and the '
                         'fixed-tau projection; the tail fit, the time-varying '
                         'background and the free-tau fit already carry the '
                         'background in the model')
    if bg_in_model and use_gpu is not False:
        print('  [per-pixel] a modelled background uses the CPU path; the GPU '
              'kernels subtract it before projecting')
    if estimator == 'poisson' and not free_tau and not _tail and n_exp > 1:
        _poisson_blocker = ('a time-varying background' if tvb_on
                            else 'a modelled background' if bg_in_model
                            else 'pile-up correction' if (correct_pileup and _n_sync_px > 0)
                            else None)
        if _poisson_blocker is None:
            _pb = gpu_backend if gpu_backend is not None else (
                None if _gpu_backend_cache is _GPU_BACKEND_UNSET else _gpu_backend_cache)
            if use_gpu is not False and _pb is not None and 'poisson' in getattr(_pb, 'estimators', ()):
                _pm = _backend_call(
                    _pb, 'batch_fixed_tau',
                    stack, A, taus_fixed,
                    min_photons, correct_pileup, _n_sync_px,
                    progress_callback,
                    fit_idx=fit_idx if _windowed else None,
                    estimator='poisson',
                    use_fallback=False,
                )
                if _pm is not None:
                    return _pm
            from .poisson_fit import fitFixedTauPoisson
            return fitFixedTauPoisson(stack, A, taus_fixed, min_photons,
                                      progress_callback,
                                      fit_idx=fit_idx if _windowed else None)
        print(f'  [per-pixel] {_poisson_blocker} is not part of the Poisson fit, '
              f'using the projection (estimator nnls)')
    _gpu_windowed_ok = not (_windowed and n_exp == 1 and tvb_on)
    if _windowed and use_gpu is not False and not _tail and n_exp == 1 and tvb_on:
        print(f'  [per-pixel] fit window with a time-varying background is not supported '
              f'on the GPU for one-exponential fits, using the CPU path')
    if use_gpu is not False and not _tail and _gpu_windowed_ok and not bg_in_model:
        _backend = gpu_backend if gpu_backend is not None else (
            None if _gpu_backend_cache is _GPU_BACKEND_UNSET else _gpu_backend_cache
        )
        if _backend is not None:
            if (not free_tau or n_exp == 1) and bg_global is not None:
                print('  [per-pixel] incomplete decay: the GPU kernels estimate the background '
                      'themselves, using the CPU path')
            elif not free_tau or n_exp == 1:
                if n_exp == 1:
                    _lo = (tau_min_ns if tau_min_ns is not None
                           else max(taus_fixed[0] * 1e9 / 20.0, 0.05)) * 1e-9
                    _hi = (tau_max_ns if tau_max_ns is not None
                           else min(taus_fixed[0] * 1e9 * 20.0, 45.0)) * 1e-9
                    _N_GRID = tau_grid_points()
                    _tau_grid = np.logspace(np.log10(_lo), np.log10(_hi), _N_GRID)
                    _basis_grid = _basis_rows(_tau_grid, t_axis, tcspc_res, n_bins,
                                              _tail, irf_fft=irf_fft, t0=t0_px,
                                              rep_period_s=rep_period_s)
                    _bb_grid = np.maximum((_basis_grid ** 2).sum(axis=1), 1e-20)
                    _maps = _backend_call(
                        _backend, 'batch_grid_scan_1exp',
                        stack, _basis_grid, _bb_grid, _tau_grid,
                        min_photons, correct_pileup, _n_sync_px,
                        progress_callback,
                        tvb_profile=tvb_profile if tvb_on else None,
                        fit_tvb=tvb_on,
                        fit_idx=fit_idx if _windowed else None,
                    )
                else:
                    _maps = _backend_call(
                        _backend, 'batch_fixed_tau',
                        stack, A, taus_fixed,
                        min_photons, correct_pileup, _n_sync_px,
                        progress_callback,
                        tvb_profile=tvb_profile if tvb_on else None,
                        fit_tvb=tvb_on,
                        fit_idx=fit_idx if _windowed else None,
                    )
                if _maps is not None:
                    return _maps
            elif ((rep_period_s is None or getattr(_backend, 'free_tau_rep_period', False) == True)
                  and (getattr(_backend, 'plugin_id', None) is not None
                       or _numba_free_tau_module(_tail, tvb_on, _n_sync_model, n_exp) is None)):
                _tau_min_s = (tau_min_ns if tau_min_ns is not None
                              else taus_fixed.min() * 1e9 * 0.1) * 1e-9
                _tau_max_s = (tau_max_ns if tau_max_ns is not None
                              else taus_fixed.max() * 1e9 * 10.0) * 1e-9
                _maps = _backend_call(
                    _backend, 'batch_free_tau_fit',
                    stack, irf_fixed, tcspc_res,
                    taus_fixed, _tau_min_s, _tau_max_s,
                    n_exp, min_photons, correct_pileup, _n_sync_px,
                    tvb_profile=tvb_profile if tvb_on else None,
                    fit_tvb=tvb_on,
                    fit_idx=fit_idx if _windowed else None,
                    n_sync_model=_n_sync_px if pileup_in_model else None,
                    use_fallback=rep_period_s is None and _numba_free_tau_module(
                        _tail, tvb_on, _n_sync_model, n_exp) is None,
                    **({'rep_period_s': rep_period_s, 'bg_per_pixel': bg_global} if rep_period_s else {}),
                )
                if _maps is not None:
                    return _maps
    if bg_in_model:
        A_bg = np.column_stack([A, np.ones(n_bins)])
    if tvb_on:
        B_cpu = np.asarray(tvb_profile, dtype=float)
        A_aug = np.column_stack([A, B_cpu, np.ones(n_bins)])
    maps = dict(
        intensity = stack.sum(axis=2),
        tau_mean_int = np.full((ny, nx), np.nan),
        tau_mean_amp = np.full((ny, nx), np.nan),
        chi2_r = np.full((ny, nx), np.nan),
        calibrated_chi2_r = np.full((ny, nx), np.nan),
    )
    for i in range(n_exp):
        maps[f'alpha_{i+1}'] = np.full((ny, nx), np.nan)
        maps[f'frac_{i+1}'] = np.full((ny, nx), np.nan)
        maps[f'tau_{i+1}'] = (np.full((ny, nx), np.nan)
                              if n_exp == 1 or free_tau
                              else np.full((ny, nx), taus_fixed[i] * 1e9))
        maps[f'a{i+1}'] = maps[f'alpha_{i+1}']
    if tvb_on:
        maps['tvb_scale'] = np.full((ny, nx), np.nan)
    fitted = skipped = 0
    t0 = time.time()
    if n_exp == 1:
        _lo = (tau_min_ns if tau_min_ns is not None
               else max(taus_fixed[0] * 1e9 / 20.0, 0.05)) * 1e-9
        _hi = (tau_max_ns if tau_max_ns is not None
               else min(taus_fixed[0] * 1e9 * 20.0, 45.0)) * 1e-9
        _N_GRID = tau_grid_points()
        tau_grid = np.logspace(np.log10(_lo), np.log10(_hi), _N_GRID)
        basis_grid = _basis_rows(tau_grid, t_axis, tcspc_res, n_bins, _tail,
                                 irf_fft=irf_fft, t0=t0_px, rep_period_s=rep_period_s)
        basis_fit = basis_grid[:, fit_idx]
        bb_grid = np.maximum((basis_fit ** 2).sum(axis=1), 1e-20)
        if bg_in_model:
            basis_cen = basis_fit - basis_fit.mean(axis=1, keepdims=True)
            bb_cen = np.maximum((basis_cen ** 2).sum(axis=1), 1e-20)
        if tvb_on:
            _tvb_prof_f = np.asarray(tvb_profile, dtype=float)[fit_idx]
            _tvb_U = np.column_stack([_tvb_prof_f, np.ones(len(fit_idx))])
            _tvb_Up = np.linalg.pinv(_tvb_U)
            _basis_perp = basis_fit - (basis_fit @ _tvb_Up.T) @ _tvb_U.T
            _bb_perp = np.maximum((_basis_perp ** 2).sum(axis=1), 1e-20)
        for yi in tqdm(range(ny), desc='  Per-pixel rows', disable=True):
            if progress_callback is not None:
                progress_callback(yi, ny)
            decay_row = stack[yi, :, :].astype(float)  
            ph_counts = decay_row.sum(axis=1)          
            valid_xi = np.where(ph_counts >= min_photons)[0]
            skipped += nx - len(valid_xi)
            if len(valid_xi) == 0:
                continue
            if tvb_on:
                dvf = decay_row[valid_xi].astype(float)
                if correct_pileup and _n_sync_px > 0:
                    dvf = np.array([coates_pileup_correction(dvf[k], _n_sync_px)
                                    for k in range(len(valid_xi))])
                dvf_f = dvf[:, fit_idx]
                d_perp = dvf_f - (dvf_f @ _tvb_Up.T) @ _tvb_U.T
                bd_p = d_perp @ _basis_perp.T
                d_sq = (d_perp ** 2).sum(axis=1)
                costs_p = d_sq[:, np.newaxis] - np.maximum(bd_p, 0.0) ** 2 / _bb_perp
                best_g = np.argmin(costs_p, axis=1)
                amp_v = np.maximum(bd_p[np.arange(len(valid_xi)), best_g] / _bb_perp[best_g], 0.0)
                resid_after = dvf_f - amp_v[:, np.newaxis] * basis_fit[best_g]
                vz = resid_after @ _tvb_Up.T
                tvb_v = np.maximum(vz[:, 0], 0.0)
                bg_z = vz[:, 1]
                tau_v = tau_grid[best_g]
                for k, xi in enumerate(valid_xi):
                    if amp_v[k] <= 0:
                        skipped += 1
                        continue
                    tau_ns = float(tau_v[k] * 1e9)
                    maps['tau_1'][yi, xi] = tau_ns
                    maps['tau_mean_amp'][yi, xi] = tau_ns
                    maps['tau_mean_int'][yi, xi] = tau_ns
                    maps['alpha_1'][yi, xi] = float(amp_v[k])
                    maps['frac_1'][yi, xi] = 1.0
                    maps['tvb_scale'][yi, xi] = float(tvb_v[k])
                    model_px = amp_v[k] * basis_fit[best_g[k]] + tvb_v[k] * _tvb_prof_f + bg_z[k]
                    resid = dvf_f[k] - model_px
                    chi2_px = float(np.sum(resid ** 2 / np.maximum(model_px, 1.0)))
                    maps['chi2_r'][yi, xi] = chi2_px / max(len(fit_idx) - 2, 1)
                    maps['calibrated_chi2_r'][yi, xi] = calibrated_chi2(dvf_f[k], model_px)
                    fitted += 1
                continue
            dv = decay_row[valid_xi] 
            if bg_in_model:
                dfit_v = dv[:, fit_idx].astype(float)
                if correct_pileup and _n_sync_px > 0:
                    dfit_v = np.array([
                        coates_pileup_correction(dfit_v[k], _n_sync_px)
                        for k in range(len(valid_xi))
                    ])
                dc_f = dfit_v - dfit_v.mean(axis=1, keepdims=True)
                basis_use = basis_cen
                bb_use = bb_cen
            else:
                peak_b_v = np.argmax(dv, axis=1)  
                bg_v = np.full(len(valid_xi), bg_global) if bg_global is not None else np.array([estimate_bg(dv[k], int(peak_b_v[k]))
                                 for k in range(len(valid_xi))])
                dc_v = np.maximum(dv - bg_v[:, np.newaxis], 0.0)  
                if correct_pileup and _n_sync_px > 0:
                    dc_v = np.array([
                        coates_pileup_correction(dc_v[k], _n_sync_px)
                        for k in range(len(valid_xi))
                    ])
                dc_f = dc_v[:, fit_idx]
                basis_use = basis_fit
                bb_use = bb_grid
            bd = dc_f @ basis_use.T
            amps_g = np.maximum(bd / bb_use, 0.0)
            dc_sq = (dc_f ** 2).sum(axis=1)
            costs = dc_sq[:, np.newaxis] - np.maximum(bd, 0.0) ** 2 / bb_use
            best_g = np.argmin(costs, axis=1)                          
            tau_v = tau_grid[best_g]                                 
            amp_v = amps_g[np.arange(len(valid_xi)), best_g]        
            if bg_in_model:
                bg_v = (dfit_v.mean(axis=1)
                        - amp_v * basis_fit[best_g].mean(axis=1))
                dv = np.array(dv, dtype=float)
                dv[:, fit_idx] = dfit_v
            good = amp_v > 0
            skipped += int((~good).sum())
            for k, xi in enumerate(valid_xi):
                if not good[k]:
                    continue
                tau_ns = float(tau_v[k] * 1e9)
                maps['tau_1'][yi, xi] = tau_ns
                maps['tau_mean_amp'][yi, xi] = tau_ns
                maps['tau_mean_int'][yi, xi] = tau_ns
                maps['alpha_1'][yi, xi] = float(amp_v[k])
                maps['frac_1'][yi, xi] = 1.0
                best_b = basis_fit[best_g[k]]
                model_px = float(amp_v[k]) * best_b + bg_v[k]
                resid = dv[k][fit_idx] - model_px
                chi2_px = float(np.sum(resid ** 2 / np.maximum(model_px, 1.0)))
                maps['chi2_r'][yi, xi] = chi2_px / max(len(fit_idx) - 2, 1)
                maps['calibrated_chi2_r'][yi, xi] = calibrated_chi2(dv[k][fit_idx], model_px)
                fitted += 1
    elif not free_tau:
        for yi in tqdm(range(ny), desc='  Per-pixel rows', disable=True):
            if progress_callback is not None:
                progress_callback(yi, ny)
            for xi in range(nx):
                decay_px = stack[yi, xi, :]
                if decay_px.sum() < min_photons:
                    skipped += 1
                    continue
                if tvb_on:
                    dfit = decay_px.astype(float)
                    if correct_pileup and _n_sync_px > 0:
                        dfit = coates_pileup_correction(dfit, _n_sync_px)
                    coeffs_px, _ = nnls(A_aug[fit_idx], dfit[fit_idx])
                    amps_px = coeffs_px[:n_exp]
                    tvb_px = coeffs_px[n_exp]
                    bg_px = coeffs_px[n_exp + 1]
                    model_px = A_fit @ amps_px + tvb_px * B_cpu[fit_idx] + bg_px
                elif bg_in_model:
                    dfit = decay_px.astype(float)
                    if correct_pileup and _n_sync_px > 0:
                        dfit = coates_pileup_correction(dfit, _n_sync_px)
                    coeffs_px, _ = nnls(A_bg[fit_idx], dfit[fit_idx])
                    amps_px = coeffs_px[:n_exp]
                    bg_px = coeffs_px[n_exp]
                    model_px = A_fit @ amps_px + bg_px
                else:
                    bg_px = bg_global if bg_global is not None else estimate_bg(decay_px, int(np.argmax(decay_px)))
                    data_corr = np.maximum(decay_px - bg_px, 0.0)
                    if correct_pileup and _n_sync_px > 0:
                        data_corr = coates_pileup_correction(data_corr, _n_sync_px)
                    amps_px, _ = nnls(A_fit, data_corr[fit_idx])
                    model_px = A_fit @ amps_px + bg_px
                resid = decay_px[fit_idx] - model_px
                chi2_px = float(np.sum(resid**2 / np.maximum(model_px, 1.0)))
                dof_px = max(len(fit_idx) - n_exp, 1)
                amp_sum = amps_px.sum()
                if amp_sum <= 0:
                    skipped += 1
                    continue
                fracs_px = amps_px / amp_sum
                taus_ns = taus_fixed * 1e9
                tau_amp = float(np.dot(fracs_px, taus_ns))
                denom = np.dot(amps_px, taus_ns)
                tau_int = float(np.dot(amps_px, taus_ns**2) / denom) \
                           if denom > 0 else np.nan
                maps['tau_mean_int'][yi, xi] = tau_int
                maps['tau_mean_amp'][yi, xi] = tau_amp
                maps['chi2_r'][yi, xi] = chi2_px / dof_px
                maps['calibrated_chi2_r'][yi, xi] = calibrated_chi2(
                    decay_px[fit_idx], model_px)
                for i in range(n_exp):
                    maps[f'alpha_{i+1}'][yi, xi] = amps_px[i]
                    maps[f'frac_{i+1}'][yi, xi] = fracs_px[i]
                if tvb_on:
                    maps['tvb_scale'][yi, xi] = tvb_px
                fitted += 1
    else:  
        tau_min_s = (tau_min_ns if tau_min_ns is not None
                     else taus_fixed.min() * 1e9 * 0.1) * 1e-9
        tau_max_s = (tau_max_ns if tau_max_ns is not None
                     else taus_fixed.max() * 1e9 * 10.0) * 1e-9
        amp_hi = float(stack.max()) * 10.0
        lo_px = np.array([tau_min_s / TAU_FIT_UNIT_S] * n_exp + [0.0] * n_exp)
        hi_px = np.array([tau_max_s / TAU_FIT_UNIT_S] * n_exp + [amp_hi] * n_exp)
        p0_px = np.concatenate([taus_fixed / TAU_FIT_UNIT_S,
                                np.full(n_exp, float(stack.max()) / n_exp)])
        if tvb_on:
            tvb_hi = float(stack.sum(axis=2).max())
            lo_px = np.concatenate([lo_px, [0.0]])
            hi_px = np.concatenate([hi_px, [tvb_hi]])
            p0_px = np.concatenate([p0_px, [float(stack.max())]])
        nbm = None if rep_period_s else _numba_free_tau_module(_tail, tvb_on, _n_sync_model, n_exp)
        if rep_period_s:
            print('  [per-pixel] free-tau with the incomplete-decay term runs in SciPy on the CPU; '
                  'the numba, CUDA and torch kernels do not model it, and no add-on that does is installed')
        if nbm is not None:
            _free_tau_numba(nbm, stack, maps, irf_fixed, tcspc_res, n_exp, fit_idx,
                            p0_px, lo_px, hi_px, min_photons, correct_pileup, _n_sync_px,
                            progress_callback, use_gpu=use_gpu)
            return maps
        for yi in tqdm(range(ny), desc='  Per-pixel rows (free-τ)', disable=True):
            if progress_callback is not None:
                progress_callback(yi, ny)
            for xi in range(nx):
                decay_px = stack[yi, xi, :].astype(float)
                if decay_px.sum() < min_photons:
                    skipped += 1
                    continue
                fit_px = decay_px
                if correct_pileup and _n_sync_px > 0:
                    fit_px = coates_pileup_correction(decay_px, _n_sync_px)
                bg_px = bg_global if bg_global is not None else estimate_bg(fit_px, int(np.argmax(fit_px)))
                def _make_full(p_px):
                    taus_p = p_px[:n_exp] * TAU_FIT_UNIT_S
                    amps_p = p_px[n_exp:2 * n_exp]
                    if _tail:
                        full = list(taus_p) + list(amps_p)
                        if tvb_on:
                            full.append(p_px[2 * n_exp])
                        return full
                    full = list(taus_p) + list(amps_p) + [shift]
                    if fit_sigma:
                        full.append(sigma)
                    if tvb_on:
                        full.append(p_px[2 * n_exp])
                    elif fit_bg:
                        full.append(bg_px)
                    if has_tail:
                        full.extend([tamp, ttau])
                    return full
                def _eval_model(full_p, _bg):
                    if _tail:
                        return tail_model(
                            full_p, tcspc_res, n_bins, n_exp,
                            0.0 if tvb_on else _bg, False,
                            fit_t0=False, t0_fixed=t0_px,
                            tvb_profile=tvb_profile if tvb_on else None,
                            fit_tvb=tvb_on, rep_period_s=rep_period_s)
                    if tvb_on:
                        return reconvolution_model(
                            full_p, tcspc_res, n_bins, irf_prompt,
                            n_exp, 0.0, has_tail, False, fit_sigma,
                            tvb_profile=tvb_profile, fit_tvb=True,
                            n_sync=_n_sync_model, rep_period_s=rep_period_s)
                    return reconvolution_model(
                        full_p, tcspc_res, n_bins, irf_prompt,
                        n_exp, _bg, has_tail, fit_bg, fit_sigma,
                        n_sync=_n_sync_model, rep_period_s=rep_period_s)
                def _resid(p_px, _decay=fit_px, _bg=bg_px):
                    m = np.maximum(_eval_model(np.array(_make_full(p_px)), _bg)[fit_idx], 1e-10)
                    n = _decay[fit_idx]
                    dev = m - n
                    pos = n > 0
                    dev[pos] += n[pos] * np.log(n[pos] / m[pos])
                    r = np.sqrt(2.0 * np.maximum(dev, 0.0))
                    r[m < n] *= -1
                    return r
                try:
                    res = least_squares(
                        _resid, p0_px,
                        bounds=(lo_px, hi_px),
                        method='trf', max_nfev=500,
                        ftol=1e-8, xtol=1e-8, gtol=1e-8)
                    p_sol = res.x
                except Exception:
                    skipped += 1
                    continue
                taus_sol = p_sol[:n_exp] * TAU_FIT_UNIT_S
                amps_sol = p_sol[n_exp:2 * n_exp]
                amp_sum = amps_sol.sum()
                if amp_sum <= 0:
                    skipped += 1
                    continue
                order = np.argsort(taus_sol)
                taus_sol = taus_sol[order]
                amps_sol = amps_sol[order]
                fracs_px = amps_sol / amp_sum
                taus_ns = taus_sol * 1e9
                tau_amp = float(np.dot(fracs_px, taus_ns))
                denom = np.dot(amps_sol, taus_ns)
                tau_int = float(np.dot(amps_sol, taus_ns**2) / denom) \
                           if denom > 0 else np.nan
                full_sol = np.array(_make_full(p_sol))
                model_sol = _eval_model(full_sol, bg_px)
                resid_sol = fit_px[fit_idx] - model_sol[fit_idx]
                chi2_px = float(np.sum(resid_sol**2 / np.maximum(model_sol[fit_idx], 1.0)))
                dof_px = max(len(fit_idx) - 2 * n_exp, 1)
                maps['tau_mean_int'][yi, xi] = tau_int
                maps['tau_mean_amp'][yi, xi] = tau_amp
                maps['chi2_r'][yi, xi] = chi2_px / dof_px
                maps['calibrated_chi2_r'][yi, xi] = calibrated_chi2(
                    fit_px[fit_idx], model_sol[fit_idx])
                for i in range(n_exp):
                    maps[f'tau_{i+1}'][yi, xi] = taus_ns[i]
                    maps[f'alpha_{i+1}'][yi, xi] = amps_sol[i]
                    maps[f'frac_{i+1}'][yi, xi] = fracs_px[i]
                if tvb_on:
                    maps['tvb_scale'][yi, xi] = float(p_sol[2 * n_exp])
                fitted += 1
    elapsed = time.time() - t0
    return maps

def fit_summed_dist(decay, tcspc_res, n_bins, irf_prompt,
                    n_components, dist_type,
                    fit_bg, fit_sigma,
                    tau_min_ns, tau_max_ns,
                    optimizer='de', n_restarts=8,
                    de_popsize=15, de_maxiter=1000,
                    workers=-1, polish=True,
                    cost_function='poisson',
                    sigma_max=3.0,
                    irf_shift_bins=2,
                    tvb_profile=None, fit_tvb=False,
                    fit_start_ns=None, fit_end_ns=None, exclude_ns=None,
                    n_sync=None, bootstrap=0, rep_period_ns=None):
    rep_period_s = rep_period_ns * 1e-9 if rep_period_ns else None
    tau_min = tau_min_ns * 1e-9
    tau_max = tau_max_ns * 1e-9
    if cost_function not in ('chi2', 'poisson'):
        raise ValueError(f'Unknown cost_function: {cost_function!r}')
    decay_work = decay.astype(float)
    if decay_work.max() == 0:
        raise ValueError('Decay has zero maximum - cannot fit.')
    peak_bin = int(np.argmax(decay_work))
    bg_init = estimate_bg(decay_work, peak_bin)
    bg_fixed = bg_init if not fit_bg else 0.0
    fit_end = find_fit_end(decay_work, peak_bin, tau_max, tcspc_res, n_bins)
    standard_fit_end = int(round(44.9455 / (tcspc_res * 1e9)))
    fit_end = min(fit_end, standard_fit_end)
    fit_start = find_fit_start(decay_work, irf_prompt, tcspc_res)
    fit_start = max(0, min(fit_start, fit_end - 10))
    if fit_end_ns is not None:
        fit_end = min(n_bins, bins_from_ns(fit_end_ns, tcspc_res))
    if fit_start_ns is not None:
        fit_start = max(0, min(bins_from_ns(fit_start_ns, tcspc_res), fit_end - 2))
    exclude_bins = [(bins_from_ns(lo, tcspc_res), bins_from_ns(hi, tcspc_res))
                    for lo, hi in (exclude_ns or [])]
    fit_idx = build_fit_idx(fit_start, fit_end, n_bins, exclude_bins)
    bg_upper = max(bg_init * 2.0, bg_init + 10.0)
    if fit_tvb and tvb_profile is None:
        raise ValueError('fit_tvb=True requires a tvb_profile.')
    tvb_init = float(bg_init * n_bins) if fit_tvb else 0.0
    tvb_upper = float(decay_work.sum()) if fit_tvb else None
    if fit_tvb:
        print(f'  TVB: free scale on measured profile, init={tvb_init:.1f}, upper={tvb_upper:.1f}')
    print(f'  Cost function: {cost_function}')
    print(f'  bg initial guess = {bg_init:.3f} cts/bin, upper bound = {bg_upper:.3f} '
          f"({'free param' if fit_bg else 'fixed'})")
    lo, hi = _build_bounds_dist(
        n_components, tau_min, tau_max, decay_work.max(),
        fit_bg, fit_sigma, bg_init=bg_init, bg_upper=bg_upper,
        sigma_max=sigma_max, irf_shift_bins=irf_shift_bins,
        fit_tvb=fit_tvb, tvb_init=tvb_init, tvb_upper=tvb_upper)
    bounds = list(zip(lo, hi))
    if cost_function == 'chi2':
        weights = np.sqrt(np.maximum(decay_work[fit_idx], 1.0))
        def residuals(params):
            model_vals = dist_reconvolution_model(
                params, tcspc_res, n_bins, irf_prompt,
                n_components, dist_type, bg_fixed, fit_bg, fit_sigma,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, rep_period_s=rep_period_s)
            return (model_vals[fit_idx] - decay_work[fit_idx]) / weights
    else:
        def residuals(params):
            model_vals = dist_reconvolution_model(
                params, tcspc_res, n_bins, irf_prompt,
                n_components, dist_type, bg_fixed, fit_bg, fit_sigma,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, rep_period_s=rep_period_s)
            n = decay_work[fit_idx]
            m = np.maximum(model_vals[fit_idx], 1e-10)
            dev = m - n
            pos = n > 0
            dev[pos] += n[pos] * np.log(n[pos] / m[pos])
            dev = np.maximum(dev, 0.0)
            r = np.sqrt(2.0 * dev)
            r[m < n] *= -1
            return r
    unit = np.ones(len(lo))
    unit[:2 * n_components] = TAU_FIT_UNIT_S
    lo_u, hi_u = np.asarray(lo) / unit, np.asarray(hi) / unit
    def lm_in_ns(p0, **kw):
        res = least_squares(lambda q: residuals(q * unit), np.asarray(p0) / unit,
                            bounds=(lo_u, hi_u), method='trf', **kw)
        res.x = res.x * unit
        return res
    if optimizer == 'lm_multistart':
        rng = np.random.default_rng(42)
        best_res = None
        best_cost = np.inf
        for i in range(n_restarts + 1):
            if i == 0:
                p0 = _pack_p0_dist(n_components, tau_min, tau_max,
                                   float(decay_work.max()), fit_bg, fit_sigma, bg_init,
                                   fit_tvb=fit_tvb, tvb_init=tvb_init)
            else:
                tau_ov = np.sort(np.exp(rng.uniform(
                    np.log(tau_min * 1.001), np.log(tau_max * 0.999), n_components)))
                p0 = _pack_p0_dist(n_components, tau_min, tau_max,
                                        float(decay_work.max()), fit_bg, fit_sigma, bg_init,
                                        fit_tvb=fit_tvb, tvb_init=tvb_init)
                p0[:n_components] = tau_ov
            try:
                res = lm_in_ns(p0, max_nfev=50000, ftol=1e-13, xtol=1e-13, gtol=1e-13)
            except Exception as exc:
                print(f'    Restart {i:2d}: failed ({exc})')
                continue
            if res.cost < best_cost:
                best_cost = res.cost
                best_res = res
                print(f'    Restart {i:2d}: cost={res.cost:.4e}  ← best')
            else:
                print(f'    Restart {i:2d}: cost={res.cost:.4e}')
        if best_res is None:
            raise RuntimeError('All restarts failed.')
        popt_work = best_res.x
        message = best_res.message
    elif optimizer == 'de':
        print(f'  Differential evolution: popsize={de_popsize}, maxiter={de_maxiter}, workers={workers}')
        n = n_components
        bounds_log = list(bounds)
        for i in range(n):
            lo_t, hi_t = bounds[i]
            bounds_log[i] = (np.log10(lo_t), np.log10(hi_t))
        for i in range(n, 2 * n):
            lo_w, hi_w = bounds[i]
            bounds_log[i] = (np.log10(lo_w), np.log10(hi_w))
        if cost_function == 'poisson':
            cost_fn = _DECostDistPoissonLogParam(
                tcspc_res, n_bins, irf_prompt, n_components, dist_type,
                bg_fixed, fit_bg, fit_sigma, fit_idx, decay_work,
                tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                rep_period_s=rep_period_s)
        else:
            cost_fn = _DECostDistLogParam(
                tcspc_res, n_bins, irf_prompt, n_components, dist_type,
                bg_fixed, fit_bg, fit_sigma, fit_idx, decay_work,
                weights, tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
                rep_period_s=rep_period_s)
        de_res = differential_evolution(
            cost_fn, bounds=bounds_log,
            maxiter=de_maxiter, popsize=de_popsize,
            workers=workers, seed=42,
            updating='deferred' if workers != 1 else 'immediate',
            init='sobol', disp=False)
        popt_work = de_res.x.copy()
        popt_work[:n] = 10.0 ** popt_work[:n]
        popt_work[n:2*n] = 10.0 ** popt_work[n:2*n]
        message = f'DE success={de_res.success}, fun={de_res.fun:.4e}'
        if polish:
            print('  Running final LM polish...')
            eps = 1e-10
            popt_work = np.clip(popt_work, np.asarray(lo) + eps, np.asarray(hi) - eps)
            try:
                pol = lm_in_ns(popt_work, max_nfev=5000, ftol=1e-13, xtol=1e-13, gtol=1e-13)
                popt_work = pol.x
                message += f'; polished cost={pol.cost:.4e}'
            except ValueError as e:
                print(f'  Warning: LM polish failed ({e}) - using DE result')
    else:
        raise ValueError(f'Unknown optimizer: {optimizer!r}')
    summary = _make_summary_dist(
        popt_work, decay, tcspc_res, n_bins, irf_prompt,
        n_components, dist_type, bg_fixed, fit_bg, fit_sigma,
        fit_idx, message, tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync,
        lo=lo, hi=hi, rep_period_s=rep_period_s)
    if bootstrap and bootstrap > 1:
        samples, failed = _bootstrap_samples(
            lambda d: fit_summed_dist(d, tcspc_res, n_bins, irf_prompt, n_components, dist_type,
                                      fit_bg, fit_sigma, tau_min_ns, tau_max_ns, optimizer=optimizer,
                                      n_restarts=n_restarts, de_popsize=de_popsize,
                                      de_maxiter=de_maxiter, workers=workers, polish=polish,
                                      cost_function=cost_function, sigma_max=sigma_max,
                                      irf_shift_bins=irf_shift_bins, tvb_profile=tvb_profile,
                                      fit_tvb=fit_tvb, exclude_ns=exclude_ns, n_sync=n_sync,
                                      rep_period_ns=rep_period_ns, **_window_ns(summary)),
            decay, bootstrap)
        summary.update(_bootstrap_fields(summary, samples, failed, tau_key='tau_centers_ns'))
    return popt_work, summary

def _make_summary_dist(popt, decay, tcspc_res, n_bins, irf_prompt,
                       n_components, dist_type, bg_fixed, fit_bg, fit_sigma,
                       fit_idx, message=None,
                       tvb_profile=None, fit_tvb=False, n_sync=None, lo=None, hi=None,
                       rep_period_s=None):
    fit_start = int(fit_idx[0])
    fit_end = int(fit_idx[-1]) + 1
    tau_centers = popt[:n_components]
    widths = popt[n_components:2 * n_components]
    amps = popt[2 * n_components:3 * n_components]
    idx = 3 * n_components
    shift = popt[idx]; idx += 1
    sigma = popt[idx] if fit_sigma else 0.0
    if fit_sigma:
        idx += 1
    if fit_bg:
        bg_fit = popt[idx]; idx += 1
    else:
        bg_fit = bg_fixed
    if fit_tvb:
        tvb_scale = popt[idx]; idx += 1
    else:
        tvb_scale = 0.0
    model = dist_reconvolution_model(popt, tcspc_res, n_bins, irf_prompt,
                                       n_components, dist_type, bg_fixed, fit_bg, fit_sigma,
                                       tvb_profile=tvb_profile, fit_tvb=fit_tvb,
                                       rep_period_s=rep_period_s)
    d_win = decay[fit_idx].astype(float)
    m_win = model[fit_idx]
    sigma_w = np.sqrt(np.maximum(d_win, 1.0))
    chi2 = float(np.sum(((d_win - m_win) / sigma_w) ** 2))
    dof = max(len(fit_idx) - len(popt), 1)
    rchi2 = chi2 / dof
    sigma_p = np.sqrt(np.maximum(m_win, 1.0))
    chi2_p = float(np.sum(((d_win - m_win) / sigma_p) ** 2))
    rchi2_p = chi2_p / dof
    calibrated_chi2_p = calibrated_chi2(d_win, m_win)
    peak_bin_loc = int(fit_idx[np.argmax(decay[fit_idx])])
    tail_start = peak_bin_loc + max(1, int(0.05 * (fit_end - peak_bin_loc)))
    tail_idx = fit_idx[fit_idx >= tail_start]
    d_tail = decay[tail_idx].astype(float)
    m_tail = model[tail_idx]
    sw_tail = np.sqrt(np.maximum(d_tail, 1.0))
    chi2_tail = float(np.sum(((d_tail - m_tail) / sw_tail) ** 2))
    dof_tail = max(len(tail_idx) - len(popt), 1)
    rchi2_tail = chi2_tail / dof_tail
    sp_tail = np.sqrt(np.maximum(m_tail, 1.0))
    chi2_tail_p = float(np.sum(((d_tail - m_tail) / sp_tail) ** 2))
    rchi2_tail_p = chi2_tail_p / dof_tail
    calibrated_chi2_tail_p = calibrated_chi2(d_tail, m_tail)
    resid = (decay - model) / np.sqrt(np.maximum(model, 1.0))
    from ..FLIM.models import _alpha_gaussian, _alpha_lorentzian, _N_QUAD
    alpha_fn = _alpha_gaussian if dist_type == 'gaussian' else _alpha_lorentzian
    tau_num_amp = 0.0;  tau_den_amp = 0.0
    tau_num_int = 0.0;  tau_den_int = 0.0
    for i in range(n_components):
        tau_c = tau_centers[i];  w = widths[i];  a = max(amps[i], 0.0)
        spread = 4.0 * w if dist_type == 'gaussian' else 8.0 * max(w / 2.0, 1e-15)
        tau_lo = max(tau_c - spread, 1e-12)
        tau_hi = max(tau_c + spread, tau_lo + 1e-12)
        tau_grid = np.linspace(tau_lo, tau_hi, _N_QUAD)
        alpha = alpha_fn(tau_grid, tau_c, w)
        alpha = alpha / max(alpha.sum(), 1e-30)
        tau_num_amp += a * float(np.dot(alpha, tau_grid))
        tau_den_amp += a
        tau_num_int += a * float(np.dot(alpha, tau_grid ** 2))
        tau_den_int += a * float(np.dot(alpha, tau_grid))
    tau_mean_amp_ns = (tau_num_amp / max(tau_den_amp, 1e-30)) * 1e9
    tau_mean_int_ns = (tau_num_int / max(tau_den_int, 1e-30)) * 1e9
    amp_sum = max(amps.sum(), 1e-30)
    fractions = amps / amp_sum
    if dist_type == 'gaussian':
        fwhms_ns = widths * 2.3548 * 1e9
    else:
        fwhms_ns = widths * 1e9 
    above = np.where(irf_prompt >= irf_prompt.max() / 2)[0]
    fwhm_pr = (above[-1] - above[0]) if len(above) > 1 else 1
    fwhm_eff = np.sqrt(fwhm_pr ** 2 + (2.3548 * sigma) ** 2) * tcspc_res * 1e9
    extras = {'irf_shift_bins_err': (3 * n_components, 1.0),
              'widths_ns_err': (np.arange(n_components, 2 * n_components), 1e9)}
    if fit_bg:
        extras['bg_fit_err'] = (3 * n_components + 1 + int(fit_sigma), 1.0)
    unc = _uncertainty_fields(
        lambda q: dist_reconvolution_model(q, tcspc_res, n_bins, irf_prompt, n_components, dist_type,
                                           bg_fixed, fit_bg, fit_sigma, tvb_profile=tvb_profile,
                                           fit_tvb=fit_tvb, rep_period_s=rep_period_s),
        popt, fit_idx, lo, hi, n_components, 0, 2 * n_components, np.arange(n_components), extras,
        prefix='tau_centers_ns')
    return dict(
        rep_period_ns = rep_period_s * 1e9 if rep_period_s else None,
        dist_type = dist_type,
        n_components = n_components,
        tcspc_res = tcspc_res,
        tau_centers_ns = tau_centers * 1e9,
        widths_ns = widths * 1e9,
        fwhms_ns = fwhms_ns,
        amps = amps,
        fractions = fractions,
        bg_fit = bg_fit,
        tvb_scale = tvb_scale,
        tau_mean_amp_ns = tau_mean_amp_ns,
        tau_mean_int_ns = tau_mean_int_ns,
        chi2 = chi2,
        reduced_chi2 = rchi2,
        reduced_chi2_tail = rchi2_tail,
        chi2_pearson = chi2_p,
        reduced_chi2_pearson = rchi2_p,
        reduced_chi2_tail_pearson = rchi2_tail_p,
        calibrated_chi2_pearson = calibrated_chi2_p,
        calibrated_chi2_tail_pearson = calibrated_chi2_tail_p,
        tail_start_bin = tail_start,
        dof = dof,
        fit_window_bins = (fit_start, fit_end),
        fit_window_ns = (fit_start * tcspc_res * 1e9, fit_end * tcspc_res * 1e9),
        fit_idx = fit_idx,
        irf_shift_bins = shift,
        irf_sigma_bins = sigma,
        irf_fwhm_eff_ns = fwhm_eff,
        model = model,
        residuals = resid,
        optimizer_msg = message,
        **unc,
    )

def fit_per_pixel_dist(stack, tcspc_res, n_bins, irf_prompt,
                       global_popt, n_components, dist_type,
                       fit_bg=True, fit_sigma=False,
                       min_photons=MIN_PHOTONS_PERPIX,
                       tau_min_ns=None, tau_max_ns=None,
                       n_tau_grid=50, n_width_grid=30,
                       progress_callback=None,
                       use_gpu='auto',
                       gpu_backend=None,
                       tvb_profile=None, fit_tvb=False,
                       fit_idx=None, rep_period_ns=None) -> dict:
    rep_period_s = rep_period_ns * 1e-9 if rep_period_ns else None
    from ..GPU._base import fit_window
    ny, nx, _ = stack.shape
    window = fit_window(fit_idx, n_bins)
    fit_idx = np.arange(n_bins) if window is None else window
    n_fit = len(fit_idx)
    tvb_on = bool(fit_tvb) and tvb_profile is not None
    if tvb_on and n_components != 1:
        print('  Per-pixel distribution TVB only supported for unimodal (1 component); ignoring TVB here.')
        tvb_on = False
    idx = 3 * n_components
    shift = global_popt[idx]; idx += 1
    sigma = global_popt[idx] if fit_sigma else 0.0
    if fit_sigma:
        idx += 1
    tau_centers_g = global_popt[:n_components]
    widths_g = global_popt[n_components:2 * n_components]
    irf_fixed = build_full_irf(irf_prompt, shift, sigma, 0.0, 1.0, n_bins)
    # raises for a period shorter than the histogram, whichever fit follows
    n_grid = period_grid_bins(rep_period_s, tcspc_res, n_bins)
    tau_lo = max(tau_centers_g.min() / 5.0, 1e-12)   if tau_min_ns is None else tau_min_ns * 1e-9
    tau_hi = tau_centers_g.max() * 5.0               if tau_max_ns is None else tau_max_ns * 1e-9
    w_lo = widths_g.min() / 5.0
    w_hi = widths_g.max() * 5.0
    tau_grid = np.logspace(np.log10(max(tau_lo, 1e-12)), np.log10(tau_hi), n_tau_grid)
    width_grid = np.logspace(np.log10(max(w_lo, 1e-12)), np.log10(w_hi), n_width_grid)
    maps = dict(
        intensity = stack.sum(axis=2),
        tau_mean_amp = np.full((ny, nx), np.nan),
        tau_mean_int = np.full((ny, nx), np.nan),
        chi2_r = np.full((ny, nx), np.nan),
        calibrated_chi2_r = np.full((ny, nx), np.nan),
    )
    for i in range(n_components):
        maps[f'tau_center_{i+1}'] = np.full((ny, nx), np.nan)
        maps[f'width_{i+1}'] = np.full((ny, nx), np.nan)
        maps[f'alpha_{i+1}'] = np.full((ny, nx), np.nan)
        maps[f'frac_{i+1}'] = np.full((ny, nx), np.nan)
    if tvb_on:
        maps['tvb_scale'] = np.full((ny, nx), np.nan)
    if n_components == 1:
        # the scan's basis; the fit with more components does not use it
        print(f'  Building distribution basis grid ({n_tau_grid}×{n_width_grid})...')
        basis, param_pairs = build_dist_basis_grid(
            tcspc_res, n_bins, irf_fixed, tau_grid, width_grid, dist_type, rep_period_s=rep_period_s)
        basis_fit = basis[:, fit_idx]
        bb_grid = np.maximum((basis_fit.astype(np.float64) ** 2).sum(axis=1), 1e-20).astype(np.float32)
        backend = None
        if use_gpu is not False:
            backend = gpu_backend if gpu_backend is not None else (
                None if _gpu_backend_cache is _GPU_BACKEND_UNSET else _gpu_backend_cache
            )
        # a backend that splits the scan into blocks says so with dist_scan_blocked
        if (backend is not None and getattr(backend, 'dist_scan_blocked', False) != True
                and stack.nbytes > _GPU_MAX_DIST_STACK_BYTES):
            print(f'  [per-pixel] {stack.nbytes/1e9:.1f} GB cube exceeds GPU limit '
                  f'({_GPU_MAX_DIST_STACK_BYTES/1e9:.1f} GB); the distribution scan is not blocked, using the CPU path')
            backend = None
        if backend is not None:
            # past the limit only the backend that blocks may have it, not its fallback
            _maps = _backend_call(
                backend, 'batch_dist_scan_unimodal',
                stack, basis_fit, bb_grid, param_pairs,
                irf_fixed, tcspc_res, n_bins, dist_type,
                min_photons, progress_callback,
                tvb_profile=tvb_profile if tvb_on else None,
                fit_tvb=tvb_on, fit_idx=fit_idx,
                use_fallback=stack.nbytes <= _GPU_MAX_DIST_STACK_BYTES)
            if _maps is not None:
                return _maps
        flat = stack.reshape(ny * nx, n_bins).astype(np.float32)
        ph_counts = flat.sum(axis=1)
        valid_idx = np.where(ph_counts >= min_photons)[0]
        if tvb_on and valid_idx.size > 0:
            tvb_fit = np.asarray(tvb_profile, dtype=float)[fit_idx]
            _U = np.column_stack([tvb_fit, np.ones(n_fit)])
            _Up = np.linalg.pinv(_U)
            _bp = basis_fit.astype(np.float64) - (basis_fit.astype(np.float64) @ _Up.T) @ _U.T
            _bbp = np.maximum((_bp ** 2).sum(axis=1), 1e-20)
            d_valid = flat[valid_idx][:, fit_idx].astype(np.float64)
            d_perp = d_valid - (d_valid @ _Up.T) @ _U.T
            bd = d_perp @ _bp.T
            costs = (d_perp ** 2).sum(axis=1)[:, None] - np.maximum(bd, 0.0) ** 2 / _bbp[None, :]
            best_g = np.argmin(costs, axis=1)
            amp_v = np.maximum(bd[np.arange(len(valid_idx)), best_g] / _bbp[best_g], 0.0)
            basis_best = basis_fit[best_g].astype(np.float64)
            resid_after = d_valid - amp_v[:, None] * basis_best
            vz = resid_after @ _Up.T
            tvb_v = np.maximum(vz[:, 0], 0.0)
            bg_z = vz[:, 1]
            tau_v = param_pairs[best_g, 0]
            w_v = param_pairs[best_g, 1]
            model_v = amp_v[:, None] * basis_best + tvb_v[:, None] * tvb_fit[None, :] + bg_z[:, None]
            chi2_v = ((d_valid - model_v) ** 2 / np.maximum(model_v, 1.0)).sum(axis=1)
            chi2_v /= distribution_dof(n_fit, 1, True)
            chi2_cal_v = calibrated_chi2(d_valid, model_v, axis=1)
            for k, fi in enumerate(valid_idx):
                if amp_v[k] <= 0:
                    continue
                yy, xx = divmod(int(fi), nx)
                maps['tau_center_1'][yy, xx] = tau_v[k] * 1e9
                maps['width_1'][yy, xx] = w_v[k] * 1e9
                maps['alpha_1'][yy, xx] = amp_v[k]
                maps['frac_1'][yy, xx] = 1.0
                maps['tau_mean_amp'][yy, xx] = tau_v[k] * 1e9
                maps['tau_mean_int'][yy, xx] = (tau_v[k] + w_v[k] ** 2 / max(tau_v[k], 1e-15)) * 1e9
                maps['chi2_r'][yy, xx] = chi2_v[k]
                maps['calibrated_chi2_r'][yy, xx] = chi2_cal_v[k]
                maps['tvb_scale'][yy, xx] = tvb_v[k]
            return maps
        t0 = time.time()
        for row_i in range(ny):
            if progress_callback is not None:
                progress_callback(row_i, ny)
            xi_range = range(nx)
            for xi in xi_range:
                flat_idx = row_i * nx + xi
                if ph_counts[flat_idx] < min_photons:
                    continue
                d = flat[flat_idx].astype(np.float64)
                d_fit = d[fit_idx]
                bg = estimate_bg(d, int(np.argmax(d)))
                dc = np.maximum(d_fit - bg, 0.0)
                bd = basis_fit.astype(np.float64) @ dc
                amps_g = np.maximum(bd / bb_grid.astype(np.float64), 0.0)
                costs = (dc ** 2).sum() - np.maximum(bd, 0.0) ** 2 / bb_grid.astype(np.float64)
                best = int(np.argmin(costs))
                tau_c_px = float(param_pairs[best, 0])
                w_px = float(param_pairs[best, 1])
                amp_px = float(amps_g[best])
                tau_amp_ns = tau_c_px * 1e9
                tau_int_ns = (tau_c_px + (w_px ** 2) / max(tau_c_px, 1e-15)) * 1e9
                model_px = amp_px * basis_fit[best].astype(np.float64) + bg
                resid_px = d_fit - model_px
                chi2_px = float(np.sum(resid_px ** 2 / np.maximum(model_px, 1.0)))
                maps['tau_center_1'][row_i, xi] = tau_c_px * 1e9
                maps['width_1'][row_i, xi] = w_px * 1e9
                maps['alpha_1'][row_i, xi] = amp_px
                maps['frac_1'][row_i, xi] = 1.0
                maps['tau_mean_amp'][row_i, xi] = tau_amp_ns
                maps['tau_mean_int'][row_i, xi] = tau_int_ns
                maps['chi2_r'][row_i, xi] = chi2_px / distribution_dof(n_fit, 1, False)
                maps['calibrated_chi2_r'][row_i, xi] = calibrated_chi2(d_fit, model_px)
    else:
        from ..FLIM.fit_tools import estimate_bg as _ebg
        from concurrent.futures import ThreadPoolExecutor
        import multiprocessing
        flat = stack.reshape(ny * nx, n_bins).astype(np.float32)
        ph_counts = flat.sum(axis=1)
        tau_lo_s = max(tau_centers_g.min() / 5.0, 1e-12)
        tau_hi_s = tau_centers_g.max() * 5.0
        w_lo_s = widths_g.min() / 5.0
        w_hi_s = widths_g.max() * 5.0
        fit_stack_max = float(stack[..., fit_idx].max())
        amp_hi = fit_stack_max * 10.0
        unit_px = np.r_[np.full(2 * n_components, TAU_FIT_UNIT_S), np.ones(n_components)]
        lo_px = np.array([tau_lo_s] * n_components + [w_lo_s] * n_components + [0.0] * n_components) / unit_px
        hi_px = np.array([tau_hi_s] * n_components + [w_hi_s] * n_components + [amp_hi] * n_components) / unit_px
        p0_px = np.concatenate([tau_centers_g, widths_g,
                                np.full(n_components, fit_stack_max / n_components)]) / unit_px
        backend = None
        if use_gpu is not False:
            backend = gpu_backend if gpu_backend is not None else (
                None if _gpu_backend_cache is _GPU_BACKEND_UNSET else _gpu_backend_cache
            )
        from ..GPU._base import GPUBackend

        def _has_dist_fit(b):
            fn = getattr(type(b), 'batch_dist_fit', None)
            return fn is not None and fn is not GPUBackend.batch_dist_fit
        if backend is not None and (_has_dist_fit(backend)
                                    or _has_dist_fit(getattr(backend, 'fallback_backend', None))):
            # the IRF the model below uses: shifted, not broadened (it is called with
            # fit_sigma False), on the period grid
            irf_px = np.pad(build_full_irf(irf_prompt, shift, 0.0, 0.0, 1.0, n_bins),
                            (0, n_grid - n_bins))
            _maps = _backend_call(
                backend, 'batch_dist_fit',
                stack, irf_px, tcspc_res, n_bins, n_components, dist_type,
                p0_px, lo_px, hi_px, unit_px, min_photons, progress_callback,
                fit_idx=fit_idx, rep_period_s=rep_period_s)
            if _maps is not None:
                return _maps
        def _fit_pixel_dist(flat_idx):
            d = flat[flat_idx].astype(np.float64)
            d_fit = d[fit_idx]
            bg = _ebg(d, int(np.argmax(d)))
            pos = d_fit > 0
            def _resid(p):
                full_p = np.concatenate([p * unit_px, [shift]])
                if fit_sigma:
                    full_p = np.concatenate([full_p, [sigma]])
                if fit_bg:
                    full_p = np.concatenate([full_p, [bg]])
                m = dist_reconvolution_model(
                    full_p, tcspc_res, n_bins, irf_prompt,
                    n_components, dist_type, bg, False, False, rep_period_s=rep_period_s)
                m = np.maximum(m[fit_idx], 1e-10)
                dev = m - d_fit
                dev[pos] += d_fit[pos] * np.log(d_fit[pos] / m[pos])
                r = np.sqrt(2.0 * np.maximum(dev, 0.0))
                r[m < d_fit] *= -1
                return r
            try:
                res = least_squares(_resid, p0_px, bounds=(lo_px, hi_px),
                                    method='trf', max_nfev=500,
                                    ftol=1e-8, xtol=1e-8, gtol=1e-8)
                return res.x * unit_px
            except Exception:
                return None
        n_workers = min(ny * nx, max(1, multiprocessing.cpu_count()))
        valid_flat = [i for i in range(ny * nx) if ph_counts[i] >= min_photons]
        n_valid = len(valid_flat)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_fit_pixel_dist, i) for i in valid_flat]
            solutions = []
            for k, f in enumerate(futures):
                solutions.append(f.result())
                if progress_callback is not None and k % max(1, n_valid // 200) == 0:
                    progress_callback(k, n_valid)
        for sol, flat_idx in zip(solutions, valid_flat):
            if sol is None:
                continue
            yi, xi = divmod(flat_idx, nx)
            tau_cs = sol[:n_components]
            ws = sol[n_components:2 * n_components]
            amp_s = sol[2 * n_components:]
            amp_sum = max(amp_s.sum(), 1e-30)
            fracs = amp_s / amp_sum
            tau_amp_ns = float(np.dot(fracs, tau_cs)) * 1e9
            tau_int_ns = float(np.dot(amp_s, tau_cs ** 2) / max(np.dot(amp_s, tau_cs), 1e-30)) * 1e9
            maps['tau_mean_amp'][yi, xi] = tau_amp_ns
            maps['tau_mean_int'][yi, xi] = tau_int_ns
            d = flat[flat_idx].astype(np.float64)
            d_fit = d[fit_idx]
            bg = _ebg(d, int(np.argmax(d)))
            full_p = np.concatenate([sol, [shift]])
            if fit_sigma:
                full_p = np.concatenate([full_p, [sigma]])
            if fit_bg:
                full_p = np.concatenate([full_p, [bg]])
            model_px = dist_reconvolution_model(
                full_p, tcspc_res, n_bins, irf_prompt,
                n_components, dist_type, bg, False, False, rep_period_s=rep_period_s)
            model_fit = model_px[fit_idx]
            resid_fit = d_fit - model_fit
            chi2_px = float(np.sum(resid_fit ** 2 / np.maximum(model_fit, 1.0)))
            maps['chi2_r'][yi, xi] = chi2_px / distribution_dof(
                n_fit, n_components, False)
            maps['calibrated_chi2_r'][yi, xi] = calibrated_chi2(
                d_fit, model_fit)
            for i in range(n_components):
                maps[f'tau_center_{i+1}'][yi, xi] = tau_cs[i] * 1e9
                maps[f'width_{i+1}'][yi, xi] = ws[i] * 1e9
                maps[f'alpha_{i+1}'][yi, xi] = amp_s[i]
                maps[f'frac_{i+1}'][yi, xi] = fracs[i]
    return maps
