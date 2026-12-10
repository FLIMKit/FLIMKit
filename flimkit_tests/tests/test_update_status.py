import sys
import pytest
from flimkit.plugins import addons
from flimkit.utils import update_status

ADDONS = (('flimkit-bridge', 'FLIMKit bridge'),)

@pytest.fixture
def env(monkeypatch):
    state = {'kind': 'pip', 'branch': None, 'current': '0.16.1', 'latest': '0.16.2', 'pip': {}, 'folder': {}, 'pypi': {'flimkit-bridge': '0.9.2'}, 'offline': False}
    def latest_flimkit(timeout):
        if state['offline']:
            raise OSError('offline')
        return state['latest']
    def pypi(dist):
        if state['offline']:
            raise OSError('offline')
        return state['pypi'][dist], 'https://files/x.whl', 'sha', 'x.whl'
    monkeypatch.setattr(update_status, 'install_kind', lambda: state['kind'])
    monkeypatch.setattr(update_status, 'git_branch', lambda: state['branch'])
    monkeypatch.setattr(update_status, 'latest_flimkit', latest_flimkit)
    monkeypatch.setattr(update_status, 'pip_version', lambda dist: state['pip'].get(dist))
    monkeypatch.setattr(update_status, 'current_version', lambda: state['current'])
    monkeypatch.setattr(addons, 'addon_list', lambda: ADDONS)
    monkeypatch.setattr(addons, 'installed_version', lambda dist, folder=None: state['folder'].get(dist))
    monkeypatch.setattr(addons, 'latest_wheel', pypi)
    return state

def test_pip_install_flimkit_row_uses_pip(env):
    row = update_status.collect_updates()['flimkit']
    assert row['installed'] == '0.16.1'
    assert row['latest'] == '0.16.2'
    assert row['how'] == 'pip'
    assert row['step'] == ('pip', [sys.executable, '-m', 'pip', 'install', '-U', 'flimkit[gui]'])

def test_clone_on_dev_uses_update_py(env):
    env['kind'] = 'git'
    env['branch'] = 'dev'
    step = update_status.collect_updates()['flimkit']['step']
    assert step[0] == 'git'
    assert step[1][0] == sys.executable
    assert step[1][-1].endswith('update.py')

def test_feature_branch_clone_gets_no_step(env):
    env['kind'] = 'git'
    env['branch'] = 'feat/x'
    row = update_status.collect_updates()['flimkit']
    assert row['latest'] == '0.16.2'
    assert row['step'] is None

def test_app_row_uses_app_step(env):
    env['kind'] = 'app'
    assert update_status.collect_updates()['flimkit']['step'] == ('app', None)

def test_dev_version_gets_no_flimkit_row(env):
    env['current'] = '0.16.1+dev.2026.12.10'
    assert update_status.collect_updates()['flimkit'] is None

def test_current_versions_give_no_rows(env):
    env['latest'] = '0.16.1'
    assert update_status.collect_updates() == {'flimkit': None, 'addons': []}

def test_folder_addon_uses_install_addon(env):
    env['latest'] = '0.16.1'
    env['folder'] = {'flimkit-bridge': '0.9.1'}
    assert update_status.collect_updates()['addons'] == [{'name': 'flimkit-bridge', 'label': 'FLIMKit bridge', 'installed': '0.9.1', 'latest': '0.9.2', 'how': 'folder', 'step': ('folder', 'flimkit-bridge')}]

def test_pip_addon_uses_pip(env):
    env['pip'] = {'flimkit-bridge': '0.9.1'}
    row = update_status.collect_updates()['addons'][0]
    assert row['how'] == 'pip'
    assert row['step'] == ('pip', [sys.executable, '-m', 'pip', 'install', '-U', 'flimkit-bridge'])

def test_current_addon_is_not_listed(env):
    env['folder'] = {'flimkit-bridge': '0.9.2'}
    assert update_status.collect_updates()['addons'] == []

def test_not_installed_addon_is_not_listed(env):
    assert update_status.collect_updates()['addons'] == []

def test_collect_updates_offline_is_empty(env):
    env['offline'] = True
    env['folder'] = {'flimkit-bridge': '0.9.1'}
    assert update_status.collect_updates() == {'flimkit': None, 'addons': []}

def test_skip_hides_until_newer(env):
    env['folder'] = {'flimkit-bridge': '0.9.1'}
    updates = update_status.collect_updates()
    skipped = update_status.skip_record(updates)
    assert skipped == {'flimkit': '0.16.2', 'flimkit-bridge': '0.9.2'}
    assert update_status.visible_updates(updates, skipped) == {'flimkit': None, 'addons': []}
    env['latest'] = '0.16.3'
    newer = update_status.visible_updates(update_status.collect_updates(), skipped)
    assert newer['flimkit']['latest'] == '0.16.3'
    assert newer['addons'] == []

def test_has_rows(env):
    assert update_status.has_rows(update_status.collect_updates()) == True
    assert update_status.has_rows({'flimkit': None, 'addons': []}) == False

class _Dist:
    def __init__(self, version, where):
        self.version = version
        self.where = where
    def locate_file(self, path):
        return self.where

def test_pip_version_ignores_plugins_folder_copy(monkeypatch, tmp_path):
    from flimkit.plugins import loader
    plugins = tmp_path / 'plugins'
    monkeypatch.setattr(loader, 'user_dir', lambda: str(plugins))
    monkeypatch.setattr(loader, 'extra_dirs', lambda: [])
    found = [_Dist('0.9.1', plugins / 'flimkit_bridge-0.9.1-py3-none-any.whl'), _Dist('0.9.0', tmp_path / 'site-packages')]
    monkeypatch.setattr(update_status.importlib.metadata, 'distributions', lambda name=None: iter(found))
    assert update_status.pip_version('flimkit-bridge') == '0.9.0'
    found.pop()
    assert update_status.pip_version('flimkit-bridge') is None

def test_pip_version_is_none_in_the_app(monkeypatch):
    monkeypatch.setattr(update_status.sys, 'frozen', True, raising=False)
    assert update_status.pip_version('flimkit-bridge') is None

def test_addon_in_both_places_updates_both(env):
    env['pip'] = {'flimkit-bridge': '0.9.2'}
    env['folder'] = {'flimkit-bridge': '0.9.1'}
    row = update_status.collect_updates()['addons'][0]
    assert row['how'] == 'both'
    assert row['installed'] == '0.9.1'
    assert row['step'] == ('both', 'flimkit-bridge')

def test_pip_flimkit_keeps_the_gui_extra(env):
    assert update_status.collect_updates()['flimkit']['step'][1][-1] == 'flimkit[gui]'

def test_install_kind_git_only_for_this_clone(monkeypatch, tmp_path):
    root = tmp_path / 'FLIMKit'
    root.mkdir()
    monkeypatch.setattr(update_status, 'REPO_ROOT', root)
    monkeypatch.setattr(update_status, '_run_git', lambda args, cwd: (True, str(tmp_path)))
    assert update_status.install_kind() == 'pip'
    monkeypatch.setattr(update_status, '_run_git', lambda args, cwd: (True, str(root)))
    assert update_status.install_kind() == 'pip'
    (root / 'update.py').write_text('')
    assert update_status.install_kind() == 'git'
