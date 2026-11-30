import json
import os
import copy
import shutil

_CONFIG_DIR = os.path.join(os.path.expanduser('~'), '.flimkit')
_CONFIG_FILE = os.path.join(_CONFIG_DIR, 'config.json')

_DEFAULTS = {
    'expert': {
        'binning_factor': 1,
        'optimizer': 'de',
        'lm_restarts': 8,
        'de_population': 30,
        'de_maxiter': 5000,
        'n_workers': -1,
        'cost_function': 'poisson',
        'channels': None,
        'min_photons': 10,
    },
    'preferences': {
        'colormap': 'viridis',
        'font_size': 9,
        'default_nexp': 2,
        'export_format': 'CSV',
        'output_directory': '',
        'auto_save_npz': True,
    },
}

class ConfigManager:

    def __init__(self):
        self._global: dict = {}
        self._project: dict = {}
        self._load()

    def get(self, dotted_key: str, default=None):
        section, _, key = dotted_key.partition('.')
        if not key:
            merged = copy.deepcopy(_DEFAULTS.get(section, {}))
            merged.update(self._global.get(section, {}))
            merged.update(self._project.get(section, {}))
            return merged
        if section in self._project and key in self._project[section]:
            return self._project[section][key]
        if section in self._global and key in self._global[section]:
            return self._global[section][key]
        if section in _DEFAULTS and key in _DEFAULTS[section]:
            return _DEFAULTS[section][key]
        return default

    def get_section(self, section: str) -> dict:
        return self.get(section)

    def set(self, dotted_key: str, value):
        section, _, key = dotted_key.partition('.')
        if section not in self._global:
            self._global[section] = {}
        if key:
            self._global[section][key] = value
        else:
            self._global[section] = value

    def update_section(self, section: str, data: dict):
        if section not in self._global:
            self._global[section] = {}
        self._global[section].update(data)
        self.save()

    def load_project_overrides(self, overrides: dict):
        self._project = overrides or {}

    def clear_project_overrides(self):
        self._project = {}

    def get_project_overrides(self) -> dict:
        return copy.deepcopy(self._project)

    def _load(self):
        yaml_path = os.path.join(_CONFIG_DIR, 'config.yaml')
        if not os.path.exists(_CONFIG_FILE) and os.path.exists(yaml_path):
            try:
                import yaml
                with open(yaml_path, 'r') as f:
                    data = yaml.safe_load(f)
                if isinstance(data, dict):
                    self._global = data
                    self.save()
                    return
            except Exception:
                pass
        if not os.path.exists(_CONFIG_FILE):
            self._global = {}
            return
        try:
            with open(_CONFIG_FILE, 'r') as f:
                data = json.load(f)
            self._global = data if isinstance(data, dict) else {}
        except Exception as exc:
            shutil.copy2(_CONFIG_FILE, _CONFIG_FILE + '.bak')
            print(f'[Config] Warning: could not read {_CONFIG_FILE} ({exc}); kept a copy as {_CONFIG_FILE}.bak')
            self._global = {}

    def save(self):
        os.makedirs(_CONFIG_DIR, exist_ok=True)
        tmp = _CONFIG_FILE + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self._global, f, indent=2)
        os.replace(tmp, _CONFIG_FILE)

    def reload(self):
        self._load()

cfg = ConfigManager()
