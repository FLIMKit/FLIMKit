import pytest

from flimkit import plugins
from flimkit.plugins import registry

tk = pytest.importorskip('tkinter')


@pytest.fixture
def root():
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip('no display available for tkinter')
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture(autouse=True)
def clean_registry():
    registry.clear()
    yield
    registry.clear()


def test_panel_renders_a_plugin_button(root):
    from flimkit.UI.roi_tools import RoiAnalysisPanel
    clicked = []
    @plugins.panel_button('render_demo', 'Send to Demo', panel='roi')
    def send(app):
        clicked.append(app)
    panel = RoiAnalysisPanel(root)
    panel.app = object()
    labels = []
    for child in panel.frame.winfo_children():
        for widget in child.winfo_children():
            text = widget.cget('text') if 'text' in widget.keys() else ''
            if text:
                labels.append(text)
    assert 'Send to Demo' in labels
    panel._run_plugin_button(plugins.get_panel_button('render_demo'))
    assert clicked == [panel.app]


def test_panel_builds_with_no_plugin_buttons(root):
    from flimkit.UI.roi_tools import RoiAnalysisPanel
    panel = RoiAnalysisPanel(root)
    assert panel.frame is not None


def _cell_panel(root):
    import numpy as np
    from flimkit.UI.fov_preview import FOVPreviewPanel
    from flimkit.UI.roi_tools import RoiAnalysisPanel
    plugins.register_segmenter('blocks', 'Blocks', lambda im: (im > 50).astype(np.int32))
    panel = RoiAnalysisPanel(root)
    preview = FOVPreviewPanel(root)
    panel.fov_preview = preview
    preview._roi_analysis_panel = panel
    image = np.zeros((40, 40), np.float32)
    image[5:15, 5:15] = 100
    preview._intensity_map = image
    panel._segmenter_box.current(0)
    return panel, preview


def test_segment_cells_adds_regions_without_a_worker(root):
    panel, preview = _cell_panel(root)
    panel._segment_cells()
    assert len(preview._roi_manager.get_all_regions()) == 1


def test_segment_cells_runs_through_the_worker(root):
    panel, preview = _cell_panel(root)
    calls = []
    def run_with_progress(task, name, on_done=None):
        calls.append(name)
        on_done(task())
    panel.run_with_progress = run_with_progress
    panel._segment_cells()
    assert calls == ['Segmenting cells (Blocks)']
    assert len(preview._roi_manager.get_all_regions()) == 1


def test_segment_cells_drops_the_result_when_the_image_changes(root):
    import numpy as np
    panel, preview = _cell_panel(root)
    def run_with_progress(task, name, on_done=None):
        outlines = task()
        preview._intensity_map = np.zeros((40, 40), np.float32)
        on_done(outlines)
    panel.run_with_progress = run_with_progress
    panel._segment_cells()
    assert preview._roi_manager.get_all_regions() == []


def test_segment_cells_drops_the_result_when_cancelled(root):
    import threading
    panel, preview = _cell_panel(root)
    def run_with_progress(task, name, on_done=None):
        cancelled = threading.Event()
        cancelled.set()
        on_done(task(None, cancelled))
    panel.run_with_progress = run_with_progress
    panel._segment_cells()
    assert preview._roi_manager.get_all_regions() == []
    assert 'cancelled' in panel._status.get()


def test_fit_roi_decay_refuses_a_stitched_image(root, monkeypatch):
    from tkinter import messagebox
    panel, preview = _cell_panel(root)
    preview._stitched_view = True
    warnings = []
    monkeypatch.setattr(messagebox, 'showwarning', lambda title, msg: warnings.append(msg))
    started = []
    panel.run_with_progress = lambda *a, **k: started.append(a)
    panel.get_fit_params = lambda: {'ptu_path': __file__}
    panel._fit_roi_decay()
    assert started == []
    assert len(warnings) == 1 and 'stitched' in warnings[0]
