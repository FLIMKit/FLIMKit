import sys

import numpy as np
import pytest

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent.parent))

from flimkit import GPU, plugins
from flimkit.FLIM.fitters import fit_per_pixel
from flimkit.GPU import PluginBackend
from flimkit.plugins import loader, registry
from flimkit_tests.mock_data import (
    MOCK_IRF_CENTER,
    MOCK_IRF_FWHM_BINS,
    MOCK_TCSPC_RES,
    generate_synthetic_biexp_decay,
)

N_BINS = 128


@pytest.fixture(autouse=True)
def no_builtin_gpu(monkeypatch):
    monkeypatch.setattr(GPU, 'BUILTIN', ())
    monkeypatch.delenv('FLIMKIT_FIT_BACKEND', raising=False)
    loader.reset()
    plugins.ensure_loaded()
    yield
    for b in plugins.fit_backends():
        registry._fit_backends.pop(b.id, None)


class FreeTauOnly(PluginBackend):

    def __init__(self):
        self.calls = []

    def batch_free_tau_fit(self, stack, irf, tcspc_res, taus_init, tau_min_s, tau_max_s,
                           n_exp, min_photons, correct_pileup, n_sync_px, **kwargs):
        self.calls.append('batch_free_tau_fit')
        ny, nx, _ = stack.shape
        return {'intensity': stack.sum(axis=2), 'from_addon': np.ones((ny, nx))}

    def __repr__(self):
        return 'FreeTauOnly()'


def _write_plugin(tmp_path, body):
    path = tmp_path / 'fast_backend.py'
    path.write_text('from flimkit.plugins import fit_backend\n'
                    'FLIMKIT_PLUGIN_API = 1\n' + body)
    return str(path)


def test_registers_and_sorts_by_priority():
    plugins.register_fit_backend('slow', 'Slow', lambda: None, priority=200)
    plugins.register_fit_backend('Fast', 'Fast', lambda: None, priority=10)
    assert [b.id for b in plugins.fit_backends()] == ['fast', 'slow']
    assert plugins.get_fit_backend('FAST').label == 'Fast'


def test_duplicate_and_builtin_ids_are_refused():
    plugins.register_fit_backend('mine', 'Mine', lambda: None)
    with pytest.raises(plugins.PluginError, match='already registered'):
        plugins.register_fit_backend('mine', 'Again', lambda: None)
    for name in ('auto', 'cpu', 'cuda', 'MLX'):
        with pytest.raises(plugins.PluginError, match='built-in'):
            plugins.register_fit_backend(name, name, lambda: None)


def test_decorator_registers_from_a_plugin_file(tmp_path):
    path = _write_plugin(tmp_path, (
        '@fit_backend("c_demo", "C demo", priority=5)\n'
        'class CDemo:\n'
        '    def batch_fixed_tau(self, *a, **k):\n'
        '        return None\n'))
    result = plugins.load_path(path)
    assert result.ok == True, result.error
    assert result.n_registered == 1
    found = plugins.get_fit_backend('c_demo')
    assert found.priority == 5
    assert found.source == path


def test_a_failed_plugin_rolls_its_backend_back(tmp_path):
    path = _write_plugin(tmp_path, (
        '@fit_backend("doomed", "Doomed")\n'
        'def make():\n'
        '    return None\n'
        'raise RuntimeError("library missing")\n'))
    result = plugins.load_path(path)
    assert result.ok == False
    assert plugins.get_fit_backend('doomed') is None


def test_auto_picks_the_addon_and_tags_it():
    plugins.register_fit_backend('c_free', 'C free-tau', FreeTauOnly)
    backend = GPU.get_backend()
    assert isinstance(backend, FreeTauOnly)
    assert backend.plugin_id == 'c_free'


def test_auto_skips_addons_that_are_unavailable_or_broken(capsys):
    def broken():
        raise OSError('libflim.so: cannot open shared object file')
    plugins.register_fit_backend('no_device', 'No device', lambda: None, priority=1)
    plugins.register_fit_backend('broken', 'Broken', broken, priority=2)
    plugins.register_fit_backend('works', 'Works', FreeTauOnly, priority=3)
    assert isinstance(GPU.get_backend(), FreeTauOnly)
    assert 'broken' in capsys.readouterr().out


def test_an_object_with_no_fit_methods_is_refused(capsys):
    plugins.register_fit_backend('empty', 'Empty', object)
    assert GPU.get_backend() is None
    assert 'none of' in capsys.readouterr().out


def test_by_name_and_environment_override(monkeypatch):
    plugins.register_fit_backend('c_free', 'C free-tau', FreeTauOnly)
    assert isinstance(GPU.get_backend('c_free'), FreeTauOnly)
    monkeypatch.setenv('FLIMKIT_FIT_BACKEND', 'cpu')
    assert GPU.get_backend() is None
    monkeypatch.setenv('FLIMKIT_FIT_BACKEND', 'c_free')
    assert isinstance(GPU.get_backend(), FreeTauOnly)


def test_unknown_name_lists_addons():
    plugins.register_fit_backend('c_free', 'C free-tau', FreeTauOnly)
    with pytest.raises(ValueError, match="'c_free'"):
        GPU.get_backend('nope')


def _irf():
    sigma = MOCK_IRF_FWHM_BINS / 2.3548
    bins = np.arange(N_BINS, dtype=float)
    irf = np.exp(-0.5 * ((bins - MOCK_IRF_CENTER) / sigma) ** 2)
    return irf / irf.sum()


def _fit(backend, free_tau, estimator='nnls'):
    stack = np.stack([np.stack([generate_synthetic_biexp_decay(
        n_bins=N_BINS, tcspc_res=MOCK_TCSPC_RES, tau1_ns=0.5, tau2_ns=3.0,
        a1=0.6, a2=0.4, bg=5.0, peak_counts=3000.0, noise=True)
        for _ in range(3)]) for _ in range(2)]).astype(np.float32)
    return fit_per_pixel(
        stack=stack, tcspc_res=MOCK_TCSPC_RES, n_bins=N_BINS, irf_prompt=_irf(),
        has_tail=False, fit_bg=False, fit_sigma=False,
        global_popt=np.array([0.5e-9, 3.0e-9, 0.6, 0.4, 0.0]), n_exp=2,
        min_photons=50, free_tau=free_tau, gpu_backend=backend, estimator=estimator)


def test_addon_free_tau_goes_ahead_of_numba():
    backend = plugins.register_fit_backend('c_free', 'C free-tau', FreeTauOnly).create()
    maps = _fit(backend, free_tau=True)
    assert backend.calls == ['batch_free_tau_fit']
    assert 'from_addon' in maps


def test_a_fit_the_addon_does_not_cover_falls_back_to_the_cpu(capsys):
    backend = plugins.register_fit_backend('c_free', 'C free-tau', FreeTauOnly).create()
    maps = _fit(backend, free_tau=False)
    assert backend.calls == []
    assert 'from_addon' not in maps
    assert np.isfinite(maps['tau_mean_amp']).all()
    assert 'does not implement batch_fixed_tau' in capsys.readouterr().out


class FakeBuiltin(PluginBackend):

    def __init__(self):
        self.calls = []

    def batch_fixed_tau(self, stack, *args, **kwargs):
        self.calls.append('batch_fixed_tau')
        return {'intensity': stack.sum(axis=2), 'from_builtin': np.ones(stack.shape[:2])}

    def __repr__(self):
        return 'FakeBuiltin()'

def test_a_free_tau_fit_the_addon_does_not_cover_falls_back(capsys):
    backend = plugins.register_fit_backend('c_fixed', 'C fixed-tau', FakeBuiltin).create()
    maps = _fit(backend, free_tau=True)
    assert backend.calls == []
    assert 'from_builtin' not in maps
    assert np.isfinite(maps['tau_1']).any()
    assert 'does not implement batch_free_tau_fit' in capsys.readouterr().out


def test_a_fit_the_addon_declines_goes_to_the_gpu_backend_it_displaced(monkeypatch):
    monkeypatch.setattr(GPU, 'BUILTIN', ('mlx',))
    monkeypatch.setattr(GPU, '_try_mlx', FakeBuiltin)
    plugins.register_fit_backend('c_free', 'C free-tau', FreeTauOnly)
    backend = GPU.get_backend()
    assert isinstance(backend, FreeTauOnly)
    assert isinstance(backend.fallback_backend, FakeBuiltin)
    maps = _fit(backend, free_tau=False)
    assert backend.fallback_backend.calls == ['batch_fixed_tau']
    assert 'from_builtin' in maps
    assert 'from_addon' in _fit(backend, free_tau=True)


def test_without_addons_auto_still_returns_the_builtin(monkeypatch):
    monkeypatch.setattr(GPU, 'BUILTIN', ('mlx',))
    monkeypatch.setattr(GPU, '_try_mlx', FakeBuiltin)
    assert isinstance(GPU.get_backend(), FakeBuiltin)


class DistScan(PluginBackend):

    def __init__(self):
        self.calls = 0

    def batch_dist_scan_unimodal(self, stack, *args, **kwargs):
        self.calls += 1
        return {'intensity': stack.sum(axis=2), 'from_addon': np.ones(stack.shape[:2])}


class BlockedDistScan(DistScan):
    dist_scan_blocked = True


def _dist_fit(backend):
    from flimkit.FLIM.fitters import fit_per_pixel_dist
    stack = np.random.default_rng(0).poisson(20.0, size=(2, 2, 64)).astype(np.float32)
    irf = np.zeros(64)
    irf[5] = 1.0
    return fit_per_pixel_dist(stack, 1e-10, 64, irf, np.array([2e-9, 0.5e-9, 1.0, 0.0]), 1,
                              'gaussian', fit_bg=False, min_photons=1, n_tau_grid=4,
                              n_width_grid=3, gpu_backend=backend)


def test_the_dist_scan_size_limit_holds_for_an_unblocked_backend(monkeypatch):
    from flimkit.FLIM import fitters
    monkeypatch.setattr(fitters, '_GPU_MAX_DIST_STACK_BYTES', 10)
    backend = DistScan()
    maps = _dist_fit(backend)
    assert backend.calls == 0
    assert 'from_addon' not in maps


def test_a_backend_that_blocks_the_dist_scan_gets_big_images(monkeypatch):
    from flimkit.FLIM import fitters
    monkeypatch.setattr(fitters, '_GPU_MAX_DIST_STACK_BYTES', 10)
    backend = BlockedDistScan()
    maps = _dist_fit(backend)
    assert backend.calls == 1
    assert 'from_addon' in maps


class DecliningBlockedDistScan(BlockedDistScan):

    def batch_dist_scan_unimodal(self, stack, *args, **kwargs):
        self.calls += 1
        return None


def test_a_big_image_the_blocked_backend_declines_does_not_reach_its_fallback(monkeypatch):
    from flimkit.FLIM import fitters
    monkeypatch.setattr(fitters, '_GPU_MAX_DIST_STACK_BYTES', 10)
    backend = DecliningBlockedDistScan()
    backend.fallback_backend = DistScan()
    maps = _dist_fit(backend)
    assert backend.calls == 1
    assert backend.fallback_backend.calls == 0
    assert 'from_addon' not in maps


class DistFit(PluginBackend):

    def __init__(self, answer=True):
        self.calls = []
        self.answer = answer

    def batch_dist_fit(self, stack, irf, tcspc_res, n_bins, n_components, dist_type,
                       p0, lo, hi, unit, min_photons, progress_callback=None, **kwargs):
        self.calls.append(dict(irf=irf, n_components=n_components, dist_type=dist_type, p0=p0,
                               lo=lo, hi=hi, unit=unit, min_photons=min_photons, **kwargs))
        if self.answer == False:
            return None
        return {'intensity': stack.sum(axis=2), 'from_addon': np.ones(stack.shape[:2])}


def _dist_fit_2(backend, use_gpu='auto', rep_period_ns=None):
    from flimkit.FLIM.fitters import fit_per_pixel_dist
    stack = np.random.default_rng(1).poisson(30.0, size=(2, 2, 64)).astype(np.float32)
    irf = np.zeros(64)
    irf[5] = 1.0
    popt = np.array([0.8e-9, 3e-9, 0.2e-9, 0.5e-9, 1.0, 1.0, 1.5])
    return fit_per_pixel_dist(stack, 1e-10, 64, irf, popt, 2, 'lorentzian', fit_bg=False,
                              min_photons=1, gpu_backend=backend, use_gpu=use_gpu,
                              fit_idx=np.arange(4, 60), rep_period_ns=rep_period_ns), stack


def test_a_two_component_distribution_fit_goes_to_the_backend_first():
    from flimkit.FLIM.irf_tools import build_full_irf
    backend = DistFit()
    maps, stack = _dist_fit_2(backend)
    assert 'from_addon' in maps
    call = backend.calls[0]
    assert call['n_components'] == 2 and call['dist_type'] == 'lorentzian'
    assert call['min_photons'] == 1
    assert np.array_equal(call['fit_idx'], np.arange(4, 60))
    # the IRF the CPU's per-pixel model uses: shifted, not broadened
    irf = np.zeros(64)
    irf[5] = 1.0
    assert np.array_equal(call['irf'], build_full_irf(irf, 1.5, 0.0, 0.0, 1.0, 64))
    top = float(stack[..., 4:60].max())
    assert np.allclose(call['unit'], [1e-9] * 4 + [1.0] * 2)
    assert np.allclose(call['p0'], [0.8, 3.0, 0.2, 0.5, top / 2, top / 2])
    assert np.allclose(call['lo'], [0.16, 0.16, 0.04, 0.04, 0.0, 0.0])
    assert np.allclose(call['hi'], [15.0, 15.0, 2.5, 2.5, 10 * top, 10 * top])


def test_the_period_reaches_the_backend_with_the_irf_padded_to_it():
    backend = DistFit()
    _dist_fit_2(backend, rep_period_ns=12.5)
    call = backend.calls[0]
    assert call['rep_period_s'] == pytest.approx(12.5e-9)
    assert call['irf'].size == 125


def test_a_declined_distribution_fit_runs_on_the_cpu():
    backend = DistFit(answer=False)
    maps, _ = _dist_fit_2(backend)
    assert len(backend.calls) == 1
    assert 'from_addon' not in maps
    assert np.isfinite(maps['tau_center_2']).any()


def test_use_gpu_false_keeps_the_distribution_fit_off_the_backend():
    backend = DistFit()
    maps, _ = _dist_fit_2(backend, use_gpu=False)
    assert backend.calls == []


def test_a_two_component_fit_does_not_build_the_one_component_basis(monkeypatch):
    from flimkit.FLIM import fitters
    built = []
    monkeypatch.setattr(fitters, 'build_dist_basis_grid', lambda *a, **k: built.append(1))
    maps, _ = _dist_fit_2(DistFit())
    assert 'from_addon' in maps
    assert built == []


def test_a_pulse_period_shorter_than_the_histogram_raises_for_two_components():
    with pytest.raises(ValueError, match='period'):
        _dist_fit_2(None, use_gpu=False, rep_period_ns=3.0)


class NoDistFit(PluginBackend):
    pass


def test_a_backend_without_the_distribution_fit_is_not_asked(capsys):
    maps, _ = _dist_fit_2(NoDistFit())
    assert 'batch_dist_fit' not in capsys.readouterr().out
    assert np.isfinite(maps['tau_center_2']).any()

def _summed_decay():
    from flimkit.FLIM.models import reconvolution_model
    p = np.array([3.0e-9, 0.6e-9, 2e4, 3e4, 0.0, 20.0])
    m = reconvolution_model(p, 0.097e-9, 300, _summed_irf(), 2, 0.0, False, True, False)
    return np.random.default_rng(3).poisson(m).astype(float)

def _summed_irf():
    x = np.arange(300)
    g = np.exp(-0.5 * ((x - 12) / 1.5) ** 2)
    return g / g.sum()

class SummedCost(PluginBackend):
    def __init__(self, decline=False):
        self.calls = []
        self.decline = decline

    def summed_de_cost(self, decay, irf_prompt, fit_idx, tcspc_res, n_bins, n_exp, bg_fixed,
                       has_tail, fit_bg, fit_sigma, cost_function='poisson', weights=None,
                       tvb_profile=None, fit_tvb=False, n_sync=None, rep_period_s=None, **kwargs):
        from flimkit.FLIM.models import _DECostLogTau, _DECostPoissonLogTau
        self.calls.append(cost_function)
        if self.decline == True:
            return None
        args = (tcspc_res, n_bins, irf_prompt, n_exp, bg_fixed, has_tail, fit_bg, fit_sigma,
                fit_idx, decay)
        kw = dict(tvb_profile=tvb_profile, fit_tvb=fit_tvb, n_sync=n_sync, rep_period_s=rep_period_s)
        if cost_function == 'poisson':
            one = _DECostPoissonLogTau(*args, **kw)
        else:
            one = _DECostLogTau(*(args + (weights,)), **kw)
        def cost(X):
            X = np.asarray(X)
            if X.ndim == 1:
                return one(X)
            return np.array([one(X[:, i]) for i in range(X.shape[1])])
        return cost

def _summed(backend, monkeypatch, cost_function='poisson'):
    from flimkit.FLIM import fitters
    monkeypatch.setattr(fitters, '_gpu_backend_cache', backend)
    popt, summary = fitters.fit_summed(_summed_decay(), 0.097e-9, 300, _summed_irf(), False, True, False,
                                       2, 0.1, 10.0, workers=1, cost_function=cost_function, de_maxiter=60)
    return popt

@pytest.mark.parametrize('cost_function', ['poisson', 'chi2'])
def test_the_summed_de_scores_its_population_on_the_backend(monkeypatch, cost_function):
    backend = SummedCost()
    plain = _summed(None, monkeypatch, cost_function)
    got = _summed(backend, monkeypatch, cost_function)
    assert backend.calls == [cost_function]
    np.testing.assert_array_equal(got, plain)

def test_a_declined_summed_cost_runs_the_de_in_python(monkeypatch):
    backend = SummedCost(decline=True)
    plain = _summed(None, monkeypatch)
    got = _summed(backend, monkeypatch)
    assert backend.calls == ['poisson']
    np.testing.assert_array_equal(got, plain)

def test_the_summed_cost_falls_through_to_the_displaced_backend(monkeypatch):
    first = SummedCost(decline=True)
    second = SummedCost()
    first.fallback_backend = second
    _summed(first, monkeypatch)
    assert first.calls == ['poisson'] and second.calls == ['poisson']
