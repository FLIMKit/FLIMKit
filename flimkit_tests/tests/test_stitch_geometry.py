import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import flimkit.formats.PTU.stitch as stitch
from flimkit.formats.PTU.stitch import _register_tile_columns
from ptu_writer import write_ptu

pytestmark = pytest.mark.unit

TILE = 256


def _scene(size, seed=0):
    rng = np.random.default_rng(seed)
    fine = gaussian_filter(rng.random((size, size)), 2) * 1000
    coarse = gaussian_filter(rng.random((size, size)), 12) * 3000
    return (fine + coarse).astype(np.float32)


def _snake_grid(n_rows, n_cols, pitch, offset):
    for r in range(n_rows):
        cols = range(n_cols) if r % 2 == 0 else reversed(range(n_cols))
        for c in cols:
            dy, dx = offset(r, c)
            yield r, c, 20 + r * pitch + dy, 20 + c * pitch + dx


def _register(pitch, offset, n_rows=4, n_cols=4):
    scene = _scene(pitch * max(n_rows, n_cols) + TILE + 80)
    truth, tiles = [], []
    for r, c, y, x in _snake_grid(n_rows, n_cols, pitch, offset):
        truth.append((y, x))
        tiles.append({
            'pixel_maps': {'intensity': scene[y:y + TILE, x:x + TILE]},
            'pixel_y': r * pitch, 'pixel_x': c * pitch,
            'tile_h': TILE, 'tile_w': TILE,
        })
    out = _register_tile_columns(tiles, verbose=False)
    placed = np.array([(t['pixel_y'], t['pixel_x']) for t in out])
    truth = np.array(truth)
    return (placed - placed[0]) - (truth - truth[0])


@pytest.mark.parametrize('pitch', [230, 231, 233, 235])
def test_row_spacing_that_is_not_a_multiple_of_ten_does_not_drift(pitch):
    error = _register(pitch, lambda r, c: (0, 0))
    assert np.abs(error).max() <= 1


def test_alternate_row_backlash_is_removed():
    error = _register(231, lambda r, c: (3, 6) if r % 2 else (0, 0))
    assert np.abs(error).max() <= 1


def test_upward_column_drift_keeps_the_top_row_in_line():
    error = _register(230, lambda r, c: (-3 * c, 0))
    assert np.abs(error).max() <= 1


def test_column_x_offset_is_applied():
    error = _register(230, lambda r, c: (0, -3 * c))
    assert np.abs(error).max() <= 1


def test_registered_positions_start_at_zero():
    tiles = [{
        'pixel_maps': {'intensity': m}, 'pixel_y': y, 'pixel_x': x,
        'tile_h': TILE, 'tile_w': TILE,
    } for m, y, x in _tiles_with_upward_drift()]
    out = _register_tile_columns(tiles, verbose=False)
    assert min(t['pixel_y'] for t in out) == 0
    assert min(t['pixel_x'] for t in out) == 0


def _tiles_with_upward_drift(pitch=230):
    scene = _scene(pitch * 3 + TILE + 80, seed=3)
    for r, c, y, x in _snake_grid(3, 3, pitch, lambda r, c: (40 - 5 * c, 0)):
        yield scene[y:y + TILE, x:x + TILE], r * pitch, c * pitch


def _place(size, xs, ys):
    scene = _scene(max(xs + ys) + size, seed=7)
    tiles = [{
        'pixel_maps': {'intensity': scene[y:y + size, x:x + size]},
        'pixel_y': y, 'pixel_x': x, 'tile_h': size, 'tile_w': size,
    } for y in ys for x in xs]
    out = _register_tile_columns(tiles, verbose=False)
    return np.array([(t['pixel_y'], t['pixel_x']) for t in out]) - [(y, x) for y in ys for x in xs]


def test_tiles_that_do_not_overlap_stay_at_their_metadata_positions():
    assert np.abs(_place(64, [0, 64], [0, 64])).max() == 0


def test_gaps_in_the_tile_grid_are_skipped():
    assert np.abs(_place(TILE, [0, 230, 690, 920], [0, 230, 690])).max() <= 1


def test_missing_tile_does_not_shift_later_tiles(tmp_path, monkeypatch):
    pitch, n_bins = 230, 8
    scene = _scene(pitch * 3 + TILE + 80, seed=5)
    positions = []
    for r, c, y, x in _snake_grid(3, 3, pitch, lambda r, c: (0, 0)):
        name = f'R 2_s{len(positions) + 1}.ptu'
        cube = np.zeros((TILE, TILE, n_bins), dtype=np.uint16)
        cube[:, :, 2] = np.round(scene[y:y + TILE, x:x + TILE] / 50).astype(np.uint16)
        cube[:, :, 2] += 1
        write_ptu(tmp_path / name, cube, 97e-12, 40e6)
        positions.append({'file': name, 'pixel_y': y, 'pixel_x': x})
    missing = 2
    (tmp_path / positions[missing]['file']).unlink()
    expected = {p['file']: (p['pixel_y'], p['pixel_x']) for p in positions}
    monkeypatch.setattr(stitch, 'get_pixel_size', lambda *a, **k: (0.3e-6, TILE))

    stitch.stitch_flim_tiles(
        xlif_path=tmp_path / 'unused.xlif', ptu_dir=tmp_path,
        output_dir=tmp_path / 'out', rotate_tiles=False,
        tile_positions=positions, verbose=False)

    present = [p for i, p in enumerate(positions) if i != missing]
    ref = present[0]
    for p in present[1:]:
        ey, ex = expected[p['file']][0] - expected[ref['file']][0], expected[p['file']][1] - expected[ref['file']][1]
        assert abs((p['pixel_y'] - ref['pixel_y']) - ey) <= 1, p['file']
        assert abs((p['pixel_x'] - ref['pixel_x']) - ex) <= 1, p['file']
