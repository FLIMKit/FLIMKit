import io
import threading
import pytest

models = pytest.importorskip('cellpose.models')
from flimkit.image import tools

DATA = bytes(range(256)) * 40


class _Response(io.BytesIO):
    def __init__(self, data, length):
        super().__init__(data)
        self.headers = {'Content-Length': str(length)}
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


@pytest.fixture
def model_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(models, 'MODEL_DIR', tmp_path)
    return tmp_path


def _serve(monkeypatch, data=DATA, length=None):
    seen = []
    def urlopen(url, timeout=60):
        seen.append(url)
        return _Response(data, len(data) if length is None else length)
    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    return seen


def test_download_saves_the_default_model_and_reports_progress(monkeypatch, model_dir):
    seen = _serve(monkeypatch)
    steps = []
    path = tools.download_cellpose_model(progress=lambda d, t: steps.append((d, t)), chunk=4096)
    name = path.rsplit('/', 1)[-1]
    assert seen == [models._MODEL_URL + name]
    assert open(path, 'rb').read() == DATA
    assert steps[-1] == (len(DATA), len(DATA))
    assert [d for d, _ in steps] == sorted(d for d, _ in steps)
    assert sorted(p.name for p in model_dir.iterdir()) == [name]


def test_an_existing_model_is_not_downloaded_again(monkeypatch, model_dir):
    path, _ = tools.cellpose_model_path()
    open(path, 'wb').write(b'already here')
    seen = _serve(monkeypatch)
    assert tools.download_cellpose_model() == path
    assert seen == []


def test_a_short_download_leaves_nothing_behind(monkeypatch, model_dir):
    _serve(monkeypatch, length=len(DATA) + 100)
    with pytest.raises(RuntimeError, match='stopped at'):
        tools.download_cellpose_model(chunk=4096)
    assert list(model_dir.iterdir()) == []


def test_a_cancelled_download_leaves_nothing_behind(monkeypatch, model_dir):
    _serve(monkeypatch)
    cancel = threading.Event()
    cancel.set()
    assert tools.download_cellpose_model(cancel_event=cancel) is None
    assert list(model_dir.iterdir()) == []
