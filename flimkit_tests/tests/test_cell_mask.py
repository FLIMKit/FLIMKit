import pytest
import numpy as np
from unittest.mock import patch, MagicMock

cellpose = pytest.importorskip('cellpose')

from flimkit.image.tools import make_cell_mask


def _blank_intensity(h=64, w=64):
    img = np.zeros((h, w), dtype=np.float32)
    img[10:24, 10:24] = 120.0
    img[40:54, 40:54] = 120.0
    return img


def _mock_model(label_map):
    m = MagicMock()
    m.eval.return_value = (label_map, None, None)
    return m


class TestMakeCellMask:
    @patch('cellpose.models.CellposeModel')
    def test_returns_bool_mask(self, mock_cls):
        img = _blank_intensity()
        labels = np.zeros(img.shape, dtype=np.int32)
        labels[10:24, 10:24] = 1
        labels[40:54, 40:54] = 2
        mock_cls.return_value = _mock_model(labels)
        mask = make_cell_mask(img, gpu=False)
        assert mask.dtype == bool
        assert mask.shape == img.shape

    @patch('cellpose.models.CellposeModel')
    def test_cell_pixels_true_background_false(self, mock_cls):
        img = _blank_intensity()
        labels = np.zeros(img.shape, dtype=np.int32)
        labels[10:24, 10:24] = 1
        labels[40:54, 40:54] = 2
        mock_cls.return_value = _mock_model(labels)
        mask = make_cell_mask(img, gpu=False)
        assert mask[16, 16]
        assert mask[47, 47]
        assert not mask[0, 0]

    @patch('cellpose.models.CellposeModel')
    def test_no_cells_returns_all_false(self, mock_cls):
        img = _blank_intensity()
        labels = np.zeros(img.shape, dtype=np.int32)
        mock_cls.return_value = _mock_model(labels)
        mask = make_cell_mask(img, gpu=False)
        assert not mask.any()

    @patch('cellpose.models.CellposeModel')
    def test_resize_scales_mask_back(self, mock_cls):
        img = np.ones((128, 128), dtype=np.float32) * 50.0
        labels_224 = np.ones((224, 224), dtype=np.int32)
        mock_cls.return_value = _mock_model(labels_224)
        mask = make_cell_mask(img, resize_to=224, gpu=False)
        assert mask.shape == (128, 128)

    @patch('cellpose.models.CellposeModel')
    def test_accepts_uint8(self, mock_cls):
        img = np.zeros((64, 64), dtype=np.uint8)
        img[20:44, 20:44] = 200
        labels = np.zeros((64, 64), dtype=np.int32)
        labels[20:44, 20:44] = 1
        mock_cls.return_value = _mock_model(labels)
        mask = make_cell_mask(img, resize_to=None, gpu=False)
        assert mask.dtype == bool
        assert mask[30, 30]

    @patch('cellpose.models.CellposeModel')
    def test_save_mask_writes_png(self, mock_cls, tmp_path):
        img = _blank_intensity()
        labels = np.ones(img.shape, dtype=np.int32)
        mock_cls.return_value = _mock_model(labels)
        out = tmp_path / 'sample.tif'
        make_cell_mask(img, save_mask=True, path=str(out), gpu=False)
        assert (tmp_path / 'sample_cell_mask.png').exists()

    @patch('cellpose.models.CellposeModel')
    def test_save_mask_with_labels_writes_png(self, mock_cls, tmp_path):
        img = _blank_intensity()
        labels = np.zeros(img.shape, dtype=np.int32)
        labels[10:24, 10:24] = 3
        mock_cls.return_value = _mock_model(labels)
        out = make_cell_mask(img, save_mask=True, path=str(tmp_path / 'sample.tif'), gpu=False, resize_to=None, return_labels=True)
        assert out.max() == 3
        assert (tmp_path / 'sample_cell_mask.png').exists()

class TestCellOutlines:
    def test_one_outline_per_cell_in_image_coordinates(self):
        from flimkit.image.tools import cell_outlines
        labels = np.zeros((64, 64), dtype=np.int32)
        labels[10:24, 10:24] = 1
        labels[40:54, 30:54] = 3
        out = [np.array(o) for o in cell_outlines(labels)]
        assert len(out) == 2
        assert out[0][:, 0].min() == 9.75 and out[0][:, 0].max() == 23.25
        assert out[1][:, 0].min() == 29.75 and out[1][:, 0].max() == 53.25
        assert out[1][:, 1].min() == 39.75 and out[1][:, 1].max() == 53.25

    def test_outline_mask_keeps_every_labelled_pixel(self):
        import cv2
        from flimkit.image.tools import cell_outlines
        from flimkit.utils.roi import RoiManager
        labels = np.zeros((96, 96), dtype=np.int32)
        labels[5, 5] = 1
        for k in range(12):
            labels[10 + k, 20 + k] = 2
        labels[40:42, 5:30] = 3
        labels[60:80, 60:64] = 4
        labels[60:64, 64:80] = 4
        cv2.circle(labels, (30, 70), 9, 5, -1)
        cv2.ellipse(labels, (75, 25), (14, 6), 30, 0, 360, 6, -1)
        manager = RoiManager()
        for coords in cell_outlines(labels):
            rid = manager.add_region('c', 'polygon', coords)
            mask = manager.compute_region_mask(rid, labels.shape)
            ids = np.unique(labels[mask])
            ids = ids[ids > 0]
            assert len(ids) == 1
            assert np.array_equal(mask, labels == ids[0])

    def test_empty_labels_give_no_outlines(self):
        from flimkit.image.tools import cell_outlines
        assert cell_outlines(np.zeros((8, 8), dtype=np.int32)) == []

    @patch('cellpose.models.CellposeModel')
    def test_return_labels_keeps_ids(self, mock_cls):
        img = _blank_intensity()
        labels = np.zeros(img.shape, dtype=np.int32)
        labels[10:24, 10:24] = 1
        labels[40:54, 40:54] = 2
        mock_cls.return_value = _mock_model(labels)
        out = make_cell_mask(img, gpu=False, resize_to=None, return_labels=True)
        assert set(np.unique(out)) == {0, 1, 2}

    @patch('cellpose.models.CellposeModel')
    def test_diameter_reaches_cellpose(self, mock_cls):
        img = _blank_intensity()
        mock_cls.return_value = _mock_model(np.zeros(img.shape, dtype=np.int32))
        make_cell_mask(img, gpu=False, resize_to=None, return_labels=True, diameter=150)
        assert mock_cls.return_value.eval.call_args.kwargs['diameter'] == 150
