import numpy as np
import pytest
from flimkit.formats.PTU.reader import PTUFile
from ptu_writer import write_ptu

@pytest.fixture
def tile(tmp_path):
    cube = np.random.default_rng(0).poisson(0.4, (15, 15, 16)).astype(np.uint16)
    cube[:4] = 0
    write_ptu(tmp_path / 'tile.ptu', cube, 97e-12, 40e6)
    return PTUFile(str(tmp_path / 'tile.ptu'), verbose=False)

@pytest.mark.parametrize('binning', [1, 2])
@pytest.mark.parametrize('turns', [0, -1])
def test_stack_is_binned_then_turned_then_thresholded(tile, binning, turns):
    expected = np.rot90(tile.raw_pixel_stack(binning=binning), k=turns, axes=(0, 1)).copy()
    total = expected.sum()
    expected[expected.sum(axis=-1) < 7 * binning ** 2] = 0
    stack = tile.raw_pixel_stack(binning=binning, min_photons=7 * binning ** 2, quarter_turns=turns)
    assert stack.dtype == np.uint32 and stack.flags['C_CONTIGUOUS']
    assert stack.shape[-1] == tile.n_bins
    assert 0 < stack.sum() < total
    assert np.array_equal(stack, expected)
    assert tile._total_photons == total

@pytest.mark.parametrize('min_photons', [0, 7, 10 ** 6])
def test_decay_above_matches_the_thresholded_stack(tile, min_photons):
    expected = tile.raw_pixel_stack(min_photons=min_photons).sum(axis=(0, 1))
    assert np.array_equal(tile.decay_above(min_photons), expected)
