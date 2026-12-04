import os
import sys

import numpy as np
import pytest

from flimkit.FLIM.fitters import fit_per_pixel

# the installed add-on, or a development copy named by FLIMKIT_ACCELERATOR_DIR
_dir = os.environ.get('FLIMKIT_ACCELERATOR_DIR',
                      os.path.expanduser('~') + os.sep + '.flimkit' + os.sep + 'plugins')
sys.path.insert(0, _dir)
try:
    import flimkit_accelerator_plugin as accel
    _lib = accel.load_library()
except Exception:
    accel = None
    _lib = None
sys.path.remove(_dir)

pytestmark = pytest.mark.skipif(_lib is None or accel.ABI_VERSION < 8,
                                reason='accelerator add-on with ABI 8 or later not found')

N_BINS = 128
RES = 12.5e-9 / N_BINS
NY, NX = 6, 8


def _irf():
    t = np.arange(N_BINS, dtype=float)
    g = np.exp(-0.5 * ((t - 15.0) / 1.5) ** 2)
    return g / g.sum()


def _tvb():
    t = np.arange(N_BINS, dtype=float)
    p = 1.0 + 0.6 * np.exp(-0.5 * ((t - 70.0) / 12.0) ** 2)
    return p / p.sum()


def _stack(taus_ns, amps, tvb, seed):
    t = np.arange(N_BINS, dtype=float) * RES
    kernel = sum(a * np.exp(-t / (tau * 1e-9)) for a, tau in zip(amps, taus_ns))
    model = np.real(np.fft.ifft(np.fft.fft(kernel) * np.fft.fft(_irf())))
    model = model / model.max() * 3000.0 + 4.0 + (3.0 * _tvb() * N_BINS if tvb else 0.0)
    rng = np.random.default_rng(seed)
    return rng.poisson(np.maximum(model, 0.0), size=(NY, NX, N_BINS)).astype(np.float32)


@pytest.mark.parametrize('window', [False, True])
@pytest.mark.parametrize('pileup', [False, True])
@pytest.mark.parametrize('tvb', [False, True])
@pytest.mark.parametrize('n_exp', [1, 2, 3])
def test_accelerator_matches_cpu_fixed_tau(n_exp, tvb, pileup, window):
    if n_exp == 1 and tvb and window:
        pytest.skip('FLIMKit fits a windowed one-component TVB fit on the CPU')
    taus_ns = {1: [2.0], 2: [0.5, 3.0], 3: [0.3, 1.5, 4.0]}[n_exp]
    amps = {1: [1.0], 2: [0.6, 0.4], 3: [0.5, 0.3, 0.2]}[n_exp]
    stack = _stack(taus_ns, amps, tvb, seed=n_exp * 8 + tvb * 4 + pileup * 2 + window)
    popt = np.concatenate([np.asarray(taus_ns) * 1e-9, np.ones(n_exp) / n_exp, [0.0]])
    kw = dict(stack=stack, tcspc_res=RES, n_bins=N_BINS, irf_prompt=_irf(), has_tail=False,
              fit_bg=False, fit_sigma=False, global_popt=popt, n_exp=n_exp, min_photons=50,
              estimator='nnls', fit_idx=np.arange(20, 120) if window else None)
    if tvb:
        kw.update(tvb_profile=_tvb(), fit_tvb=True)
    if pileup:
        kw.update(correct_pileup=True, n_sync=50.0 * float(stack.sum(axis=2).max()) * NY * NX)
    used = []

    class Spy(accel.CKernels):
        def batch_fixed_tau(self, *args, **kwargs):
            maps = accel.CKernels.batch_fixed_tau(self, *args, **kwargs)
            used.append(maps is not None)
            return maps

        def batch_grid_scan_1exp(self, *args, **kwargs):
            maps = accel.CKernels.batch_grid_scan_1exp(self, *args, **kwargs)
            used.append(maps is not None)
            return maps

    cpu = fit_per_pixel(**kw, use_gpu=False)
    addon = fit_per_pixel(**kw, gpu_backend=Spy(_lib, accel.load_cuda_library()))
    assert used == [True], 'the add-on did not fit'
    assert np.array_equal(cpu['intensity'], addon['intensity'])
    for key in cpu:
        if key.startswith(('alpha_', 'frac_', 'tau_', 'chi2_r', 'calibrated_chi2_r',
                           'tvb_scale')) is False:
            continue
        a = np.asarray(cpu[key], dtype=float)
        b = np.asarray(addon[key], dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), key
        assert np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True), key


@pytest.mark.parametrize('tvb', [False, True])
@pytest.mark.parametrize('dist_type', ['gaussian', 'lorentzian'])
def test_accelerator_matches_cpu_distribution(dist_type, tvb):
    from flimkit.FLIM.fitters import fit_per_pixel_dist
    stack = _stack([2.0], [1.0], tvb, seed=40 + tvb)
    kw = dict(stack=stack, tcspc_res=RES, n_bins=N_BINS, irf_prompt=_irf(),
              global_popt=np.array([2.0e-9, 0.5e-9, 1.0, 0.0]), n_components=1,
              dist_type=dist_type, fit_bg=False, min_photons=50, n_tau_grid=40, n_width_grid=20)
    if tvb:
        kw.update(tvb_profile=_tvb(), fit_tvb=True)
    used = []

    class Spy(accel.CKernels):
        def batch_dist_scan_unimodal(self, *args, **kwargs):
            maps = accel.CKernels.batch_dist_scan_unimodal(self, *args, **kwargs)
            used.append(maps is not None)
            return maps

    cpu = fit_per_pixel_dist(**kw, use_gpu=False)
    addon = fit_per_pixel_dist(**kw, gpu_backend=Spy(_lib, accel.load_cuda_library()))
    assert used == [True], 'the add-on did not fit'
    assert sorted(cpu) == sorted(addon)
    for key in cpu:
        a = np.asarray(cpu[key], dtype=float)
        b = np.asarray(addon[key], dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), key
        assert np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True), key


@pytest.mark.parametrize('dist_type', ['gaussian', 'lorentzian'])
def test_accelerator_matches_cpu_two_component_distribution(dist_type):
    if accel.ABI_VERSION < 10:
        pytest.skip('this add-on has no two-component distribution fit')
    from flimkit.FLIM.fitters import fit_per_pixel_dist
    from flimkit.FLIM.models import dist_reconvolution_model
    p = np.array([0.8e-9, 3.0e-9, 0.15e-9, 0.4e-9, 0.5, 0.5, 0.0])
    model = dist_reconvolution_model(p, RES, N_BINS, _irf(), 2, dist_type, 0.0, False, False)
    model = model / model.max() * 2000.0 + 3.0
    stack = np.random.default_rng(50).poisson(model, size=(4, 4, N_BINS)).astype(np.float32)
    start = np.array([0.88e-9, 3.3e-9, 0.135e-9, 0.36e-9, 0.5, 0.5, 0.0])
    kw = dict(stack=stack, tcspc_res=RES, n_bins=N_BINS, irf_prompt=_irf(), global_popt=start,
              n_components=2, dist_type=dist_type, fit_bg=False, min_photons=50)
    used = []

    class Spy(accel.CKernels):
        def batch_dist_fit(self, *args, **kwargs):
            maps = accel.CKernels.batch_dist_fit(self, *args, **kwargs)
            used.append(maps is not None)
            return maps

    cpu = fit_per_pixel_dist(**kw, use_gpu=False)
    addon = fit_per_pixel_dist(**kw, gpu_backend=Spy(_lib, accel.load_cuda_library()))
    assert used == [True], 'the add-on did not fit'
    assert sorted(cpu) == sorted(addon)
    for key in cpu:
        assert np.array_equal(np.isnan(cpu[key]), np.isnan(addon[key])), key
    # both are local fits of the same deviance from the same start; on two separate
    # components they reach the same minimum
    for key in ('tau_mean_amp', 'tau_mean_int'):
        assert np.allclose(cpu[key], addon[key], rtol=1e-4, atol=0, equal_nan=True), key
