from unittest.mock import MagicMock
import pytest

pytest.importorskip('tkinter')


def _restore(fit_result, stitched):
    from flimkit.UI.gui import _UIBuilder
    app = MagicMock()
    app.load_roi_fit.return_value = fit_result
    app._summary_rows_from_session.return_value = []
    app._fov_preview._stitched_view = stitched
    app._fov_preview._lifetime_map = None
    app._fov_preview._intensity_map = None
    _UIBuilder._load_fitted_data_from_file(app, 'session.npz', suppress_popups=True)
    return app._fov_preview


def test_restoring_a_fov_session_clears_the_stitched_view():
    preview = _restore({'fov_ptu_path': '/data/Ado_1.ptu'}, stitched=True)
    assert preview._ptu_path == '/data/Ado_1.ptu'
    assert preview._stitched_view is False


def test_a_session_without_a_ptu_keeps_the_stitched_view():
    preview = _restore({'fov_ptu_path': ''}, stitched=True)
    assert preview._stitched_view is True
