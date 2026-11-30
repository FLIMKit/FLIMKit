import numpy as np
import pytest
from types import SimpleNamespace

class _Captured(Exception):
    pass

def test_fit_flim_tiles_passes_fit_window(tmp_path, monkeypatch):
    from mock_data import generate_mock_xlif, generate_mock_ptu_tiles
    import flimkit.FLIM.fitters as fitters
    from flimkit.formats.PTU.stitch import fit_flim_tiles
    xlif = generate_mock_xlif(tmp_path / 'test.xlif', n_tiles=4, layout='2x2', tile_size=32)
    ptu_dir = tmp_path / 'PTUs'
    ptu_dir.mkdir()
    generate_mock_ptu_tiles(ptu_dir, ptu_basename='R 2', n_tiles=4, tile_shape=(32, 32), n_bins=64, mean_photons=50)
    def fake_fit_summed(*a, **kw):
        raise _Captured(kw)
    monkeypatch.setattr(fitters, 'fit_summed', fake_fit_summed)
    irf_path = tmp_path / 'irf.npy'
    np.save(irf_path, np.exp(-0.5 * ((np.arange(64) - 10) / 2.0) ** 2))
    args = SimpleNamespace(nexp=1, fit_start_ns=1.0, fit_end_ns=20.0, exclude_ns='5-6', irf_shift_bins=3,
                           machine_irf=str(irf_path))
    with pytest.raises(_Captured) as got:
        fit_flim_tiles(xlif, ptu_dir, tmp_path / 'out', args, ptu_basename='R 2', verbose=False)
    kw = got.value.args[0]
    assert kw['fit_start_ns'] == 1.0
    assert kw['fit_end_ns'] == 20.0
    assert kw['exclude_ns'] == [(5.0, 6.0)]
    assert kw['irf_shift_bins'] == 3

def test_session_saved_without_objects_loads_without_pickle(tmp_path):
    from flimkit.utils.session import load_session_npz, plain_array
    path = tmp_path / 's.npz'
    np.savez_compressed(path, summary_values=plain_array(np.array([1.5, 'n/a'], dtype=object)),
                        decay=np.arange(4.0))
    loaded = load_session_npz(path)
    assert loaded['summary_values'].tolist() == ['1.5', 'n/a']
    assert loaded['decay'].tolist() == [0.0, 1.0, 2.0, 3.0]

def test_old_session_object_field_is_skipped_not_fatal(tmp_path, capsys):
    from flimkit.utils.session import load_session_npz
    path = tmp_path / 'old.npz'
    np.savez_compressed(path, summary_params=np.array(['tau', 3], dtype=object), decay=np.ones(3))
    loaded = load_session_npz(path)
    assert 'summary_params' not in loaded
    assert loaded['decay'].tolist() == [1.0, 1.0, 1.0]
    assert 'summary_params' in capsys.readouterr().out

def test_bad_config_is_kept_as_bak(tmp_path, monkeypatch):
    import flimkit.utils.config_manager as cm
    cfg_file = tmp_path / 'config.json'
    cfg_file.write_text('{"plugins": {"enabled": tr')
    monkeypatch.setattr(cm, '_CONFIG_FILE', str(cfg_file))
    monkeypatch.setattr(cm, '_CONFIG_DIR', str(tmp_path))
    mgr = cm.ConfigManager()
    mgr.set('expert.optimizer', 'lm')
    mgr.save()
    assert (tmp_path / 'config.json.bak').read_text() == '{"plugins": {"enabled": tr'
    assert cm.ConfigManager().get('expert.optimizer') == 'lm'

def test_project_from_newer_version_keeps_its_scans(tmp_path):
    import json
    from flimkit.project import ProjectFile, PROJECT_FILENAME
    (tmp_path / PROJECT_FILENAME).write_text(json.dumps({'scans': {'tile': {
        'stem': 'tile', 'scan_type': 'stitched', 'source_path': str(tmp_path / 'tile.xlif'),
        'out_st': str(tmp_path / 'out'), 'added_in_a_later_version': 1}}}))
    pf = ProjectFile.load_or_create(tmp_path)
    assert pf.scans['tile'].out_st == str(tmp_path / 'out')
    pf.save()
    assert not (tmp_path / (PROJECT_FILENAME + '.tmp')).exists()
    assert json.loads((tmp_path / PROJECT_FILENAME).read_text())['scans']['tile']['out_st'] == str(tmp_path / 'out')

def test_subset_nnls_matches_scipy():
    from scipy.optimize import nnls
    from flimkit.GPU._base import subset_solvers, pick_nnls
    rng = np.random.default_rng(3)
    t = np.arange(64.0)
    A = np.column_stack([np.exp(-t / 3.0), np.exp(-t / 12.0), np.exp(-t / 40.0), np.ones(64)])
    B = rng.poisson(A @ np.array([50.0, 0.0, 20.0, 1.0]) + 2.0, size=(400, 64)).astype(float)
    B[:50] = rng.poisson(5.0, size=(50, 64))
    flat, gram = subset_solvers(A)
    got = pick_nnls(B @ flat.T, gram)
    want = np.array([nnls(A, b)[0] for b in B])
    assert np.allclose(got, want, atol=1e-6, rtol=1e-6)
    clamped = np.maximum(B @ np.linalg.pinv(A).T, 0.0)
    assert np.abs(clamped - want).max() > 1.0
