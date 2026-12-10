import hashlib
import json
import pytest
from flimkit.plugins import addons

WHEEL = b'pretend wheel bytes'


def _pypi(monkeypatch, version='0.9.2', data=WHEEL, sha=None, filename=None):
    filename = filename or f'flimkit_bridge-{version}-py3-none-any.whl'
    listing = {'info': {'version': version}, 'releases': {version: [
        {'filename': f'flimkit_bridge-{version}.tar.gz', 'url': 'https://files/x.tar.gz', 'digests': {'sha256': 'x'}},
        {'filename': filename, 'url': 'https://files/' + filename,
         'digests': {'sha256': sha or hashlib.sha256(data).hexdigest()}},
    ]}}
    calls = []
    def fetch(url, timeout=30):
        calls.append(url)
        return json.dumps(listing).encode() if url.startswith('https://pypi.org') else data
    monkeypatch.setattr(addons, '_fetch', fetch)
    return calls


def test_install_saves_the_wheel_and_drops_the_old_one(monkeypatch, tmp_path):
    (tmp_path / 'flimkit_bridge-0.9.1-py3-none-any.whl').write_bytes(b'old')
    calls = _pypi(monkeypatch)
    version, path = addons.install_addon('flimkit-bridge', folder=str(tmp_path))
    assert version == '0.9.2'
    assert calls == ['https://pypi.org/pypi/flimkit-bridge/json', 'https://files/flimkit_bridge-0.9.2-py3-none-any.whl']
    assert sorted(p.name for p in tmp_path.iterdir()) == ['flimkit_bridge-0.9.2-py3-none-any.whl']
    assert (tmp_path / 'flimkit_bridge-0.9.2-py3-none-any.whl').read_bytes() == WHEEL
    assert addons.installed_version('flimkit-bridge', folder=str(tmp_path)) == '0.9.2'


def test_a_checksum_mismatch_installs_nothing(monkeypatch, tmp_path):
    _pypi(monkeypatch, sha='0' * 64)
    with pytest.raises(RuntimeError, match='checksum'):
        addons.install_addon('flimkit-bridge', folder=str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_only_the_listed_add_ons_can_be_installed(monkeypatch, tmp_path):
    calls = _pypi(monkeypatch)
    with pytest.raises(ValueError, match='not one of'):
        addons.install_addon('requests', folder=str(tmp_path))
    assert calls == []


def test_a_release_without_a_pure_python_wheel_is_refused(monkeypatch, tmp_path):
    _pypi(monkeypatch, filename='flimkit_bridge-0.9.2-cp314-cp314-macosx_11_0_arm64.whl')
    with pytest.raises(RuntimeError, match='pure-Python'):
        addons.install_addon('flimkit-bridge', folder=str(tmp_path))


def test_downloads_must_be_https():
    with pytest.raises(ValueError, match='HTTPS'):
        addons._fetch('http://pypi.org/pypi/flimkit-bridge/json')


def test_nothing_installed_reads_as_none(tmp_path):
    assert addons.installed_version('flimkit-web-ui', folder=str(tmp_path)) is None


def test_the_menu_lists_every_add_on(monkeypatch, tmp_path):
    tk = pytest.importorskip('tkinter')
    from unittest.mock import MagicMock
    from flimkit.UI.gui import _UIBuilder
    (tmp_path / 'flimkit_mufle-0.1.1-py3-none-any.whl').write_bytes(b'x')
    monkeypatch.setattr(addons, 'user_dir', lambda: str(tmp_path))
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('no display available for tkinter')
    root.withdraw()
    menu = tk.Menu(root, tearoff=0)
    _UIBuilder._fill_addons_menu(MagicMock(), menu)
    labels = [menu.entrycget(i, 'label') for i in range(menu.index('end') + 1)]
    root.destroy()
    assert len(labels) == len(addons.ADDONS)
    assert 'Update MuFLE unmixing (0.1.1 installed)' in labels
    assert 'Install Web UI' in labels
