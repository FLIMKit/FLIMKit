import importlib.metadata
import os
import sys
from pathlib import Path
from flimkit._version import __version__
from flimkit.plugins import addons, loader
from flimkit.utils.update_check import _compare_versions, _get_latest_version_from_github, _parse_version_tuple, _run_git

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
UPDATE_BRANCHES = ('main', 'dev')

def current_version():
    return __version__

def install_kind():
    if getattr(sys, 'frozen', False):
        return 'app'
    ok, top = _run_git(['rev-parse', '--show-toplevel'], cwd=REPO_ROOT)
    if ok and Path(top).resolve() == Path(REPO_ROOT).resolve() and (Path(REPO_ROOT) / 'update.py').exists():
        return 'git'
    return 'pip'

def git_branch():
    ok, branch = _run_git(['rev-parse', '--abbrev-ref', 'HEAD'], cwd=REPO_ROOT)
    return branch if ok else None

def _in_plugin_dirs(path):
    path = os.path.realpath(str(path))
    for d in [loader.user_dir()] + loader.extra_dirs():
        d = os.path.realpath(d)
        if path == d or path.startswith(d + os.sep):
            return True
    return False

def pip_version(dist):
    if getattr(sys, 'frozen', False):
        return None
    for found in importlib.metadata.distributions(name=dist):
        if not _in_plugin_dirs(found.locate_file('')):
            return found.version
    return None

def latest_flimkit(timeout):
    latest, _, err = _get_latest_version_from_github('FLIMKit/FLIMKit', timeout=timeout)
    if latest is None:
        raise RuntimeError(err or 'no release found')
    return latest

def pip_step(dist):
    return ('pip', [sys.executable, '-m', 'pip', 'install', '-U', dist])

def _is_older(installed, latest):
    return _compare_versions(installed, latest) == -1

def _flimkit_row(timeout):
    installed = current_version()
    if '+dev' in installed:
        return None
    latest = latest_flimkit(timeout)
    if not _is_older(installed, latest):
        return None
    kind = install_kind()
    if kind == 'app':
        step = ('app', None)
    elif kind == 'git':
        step = ('git', [sys.executable, str(REPO_ROOT / 'update.py')]) if git_branch() in UPDATE_BRANCHES else None
    else:
        step = pip_step('flimkit[gui]')
    return {'name': 'flimkit', 'label': 'FLIMKit', 'installed': installed, 'latest': latest, 'how': kind, 'step': step}

def _addon_row(dist, label):
    in_pip = pip_version(dist)
    in_folder = addons.installed_version(dist)
    if in_pip is None and in_folder is None:
        return None
    latest = addons.latest_wheel(dist)[0]
    found = [v for v in (in_pip, in_folder) if v is not None]
    installed = min(found, key=lambda v: _parse_version_tuple(v) or (0, 0, 0))
    if not _is_older(installed, latest):
        return None
    if in_pip is not None and in_folder is not None:
        how, step = 'both', ('both', dist)
    elif in_pip is not None:
        how, step = 'pip', pip_step(dist)
    else:
        how, step = 'folder', ('folder', dist)
    return {'name': dist, 'label': label, 'installed': installed, 'latest': latest, 'how': how, 'step': step}

def collect_updates(timeout=5.0):
    updates = {'flimkit': None, 'addons': []}
    try:
        updates['flimkit'] = _flimkit_row(timeout)
    except Exception as e:
        print(f'[Updates] flimkit: {e}')
    for dist, label in addons.addon_list():
        try:
            row = _addon_row(dist, label)
        except Exception as e:
            print(f'[Updates] {dist}: {e}')
            continue
        if row is not None:
            updates['addons'].append(row)
    return updates

def visible_updates(updates, skipped):
    keep = lambda row: row is not None and skipped.get(row['name']) != row['latest']
    flimkit_row = updates['flimkit']
    return {'flimkit': flimkit_row if keep(flimkit_row) else None, 'addons': [r for r in updates['addons'] if keep(r)]}

def skip_record(updates):
    rows = ([updates['flimkit']] if updates['flimkit'] else []) + updates['addons']
    return {r['name']: r['latest'] for r in rows}

def has_rows(updates):
    return updates['flimkit'] is not None or len(updates['addons']) > 0
