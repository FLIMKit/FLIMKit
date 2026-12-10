import glob
import hashlib
import json
import os
import urllib.request
from flimkit.plugins.loader import user_dir

ADDONS = (
    ('flimkit-bridge', 'FLIMKit bridge (QuPath and Fiji)'),
    ('flimkit-web-ui', 'Web UI'),
    ('flimkit-mufle', 'MuFLE unmixing'),
    ('flimkit-zstack-explorer', 'Z-stack explorer (viewer needs PyVista, source installs only)'),
)
PYPI_JSON = 'https://pypi.org/pypi/{}/json'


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
    if dist not in [d for d, _ in ADDONS]:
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
