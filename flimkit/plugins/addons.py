import glob
import hashlib
import json
import os
import re
import urllib.request
from flimkit.plugins.loader import user_dir

ADDONS = (
    ('flimkit-bridge', 'FLIMKit bridge (QuPath and Fiji)'),
    ('flimkit-web-ui', 'Web UI'),
    ('flimkit-mufle', 'MuFLE unmixing'),
    ('flimkit-anisotropy', 'Time-resolved anisotropy'),
    ('flimkit-zstack-explorer', 'Z-stack explorer (viewer needs PyVista, source installs only)'),
)
ADDONS_URL = 'https://raw.githubusercontent.com/FLIMKit/flimkit-addons/main/addons.json'
PYPI_JSON = 'https://pypi.org/pypi/{}/json'


def _cache_path():
    return os.path.join(os.path.expanduser('~'), '.flimkit', 'addons.json')


def parse_addon_list(data):
    found = []
    for item in data.get('addons', []) if isinstance(data, dict) else []:
        dist = item.get('package') if isinstance(item, dict) else None
        label = item.get('label') if isinstance(item, dict) else None
        if isinstance(dist, str) and re.fullmatch(r'flimkit-[a-z0-9-]{1,60}', dist) and isinstance(label, str) and 0 < len(label) <= 120:
            found.append((dist, label))
    return tuple(found)


def addon_list(cache=None):
    try:
        with open(cache or _cache_path(), encoding='utf-8') as fh:
            found = parse_addon_list(json.load(fh))
        if found:
            return found
    except (OSError, ValueError):
        pass
    return ADDONS


def refresh_addon_list(cache=None):
    found = parse_addon_list(json.loads(_fetch(ADDONS_URL)))
    if not found:
        raise ValueError(f'{ADDONS_URL} listed no usable add-ons, so the saved list was kept')
    cache = cache or _cache_path()
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache + '.part', 'w', encoding='utf-8') as fh:
        json.dump({'addons': [{'package': d, 'label': l} for d, l in found]}, fh, indent=1)
    os.replace(cache + '.part', cache)
    return found


def _stem(dist):
    return dist.replace('-', '_')


def installed_version(dist, folder=None):
    found = sorted(glob.glob(os.path.join(folder or user_dir(), _stem(dist) + '-*.whl')))
    if found:
        return os.path.basename(found[-1]).split('-')[1]
    return None


def _fetch(url, timeout=30):
    if not url.startswith('https://'):
        raise ValueError(f'refusing to download over a non-HTTPS link: {url}')
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def latest_wheel(dist):
    info = json.loads(_fetch(PYPI_JSON.format(dist)))
    version = info['info']['version']
    for f in info['releases'].get(version, []):
        if f['filename'].endswith('-py3-none-any.whl'):
            return version, f['url'], f['digests']['sha256'], f['filename']
    raise RuntimeError(f'{dist} {version} has no pure-Python wheel on PyPI, so it cannot be added to the app')


def install_addon(dist, folder=None):
    if dist not in [d for d, _ in addon_list()]:
        raise ValueError(f'{dist} is not one of the FLIMKit add-ons this menu installs')
    folder = folder or user_dir()
    version, url, sha256, filename = latest_wheel(dist)
    data = _fetch(url)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f'{filename} did not match the checksum PyPI lists for it, so it was not installed')
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, filename)
    with open(target + '.part', 'wb') as fh:
        fh.write(data)
    os.replace(target + '.part', target)
    for old in glob.glob(os.path.join(folder, _stem(dist) + '-*.whl')):
        if old != target:
            os.remove(old)
    return version, target
