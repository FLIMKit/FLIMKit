import pytest

from flimkit import plugins
from flimkit.plugins import registry
from flimkit.utils import config_manager


@pytest.fixture(autouse=True)
def clean():
    # conftest already gives each test an empty config and a no-op save
    registry.clear()
    yield
    registry.clear()

CHOICES = [('auto', 'Auto'), ('cpu', 'CPU (C)'), ('gpu', 'GPU (CUDA)')]

def test_a_setting_starts_at_its_default():
    s = plugins.register_setting('demo.device', 'Fits on', CHOICES, default='auto')
    assert plugins.get_setting('demo.device') == 'auto'
    assert s.value == 'auto'
    assert [x.id for x in plugins.settings()] == ['demo.device']

def test_plain_strings_are_their_own_labels():
    s = plugins.register_setting('demo.mode', 'Mode', ['fast', 'exact'], default='exact')
    assert s.choices == [('fast', 'fast'), ('exact', 'exact')]

def test_set_setting_saves_to_the_config_file(monkeypatch):
    saves = []
    monkeypatch.setattr(config_manager.cfg, 'save', lambda: saves.append(1))
    plugins.register_setting('demo.device', 'Fits on', CHOICES, default='auto')
    plugins.set_setting('demo.device', 'gpu')
    assert plugins.get_setting('demo.device') == 'gpu'
    assert config_manager.cfg._global['plugin_settings'] == {'demo.device': 'gpu'}
    assert saves == [1]

def test_a_value_that_is_not_a_choice_is_refused():
    plugins.register_setting('demo.device', 'Fits on', CHOICES, default='auto')
    with pytest.raises(plugins.PluginError):
        plugins.set_setting('demo.device', 'tpu')

def test_a_stale_stored_value_reads_as_the_default():
    config_manager.cfg._global = {'plugin_settings': {'demo.device': 'removed-choice'}}
    plugins.register_setting('demo.device', 'Fits on', CHOICES, default='cpu')
    assert plugins.get_setting('demo.device') == 'cpu'

def test_bad_registrations_are_refused():
    with pytest.raises(plugins.PluginError):
        plugins.register_setting('', 'x', CHOICES)
    with pytest.raises(plugins.PluginError):
        plugins.register_setting('demo.x', 'x', [])
    with pytest.raises(plugins.PluginError):
        plugins.register_setting('demo.x', 'x', CHOICES, default='nope')
    plugins.register_setting('demo.x', 'x', CHOICES)
    with pytest.raises(plugins.PluginError):
        plugins.register_setting('demo.x', 'x', CHOICES)

def test_default_is_the_first_choice_when_not_given():
    plugins.register_setting('demo.x', 'x', CHOICES)
    assert plugins.get_setting('demo.x') == 'auto'

def test_an_unknown_setting_is_none():
    assert plugins.get_setting('nobody.registered') is None

def test_a_failed_plugin_rolls_its_settings_back():
    plugins.register_setting('demo.x', 'x', CHOICES, source='broken_plugin')
    registry._rollback('broken_plugin')
    assert plugins.settings() == []
    assert plugins.get_setting('demo.x') is None

def test_a_number_setting_starts_at_its_default():
    s = plugins.register_setting('demo.port', 'Port', kind='int', default=8766,
                                 minimum=1024, maximum=65535)
    assert s.kind == 'int'
    assert plugins.get_setting('demo.port') == 8766

def test_a_number_setting_saves_and_reads_back(monkeypatch):
    monkeypatch.setattr(config_manager.cfg, 'save', lambda: None)
    plugins.register_setting('demo.port', 'Port', kind='int', default=8766,
                             minimum=1024, maximum=65535)
    plugins.set_setting('demo.port', 9000)
    assert plugins.get_setting('demo.port') == 9000

@pytest.mark.parametrize('bad', [80, 70000, 'abc', 9000.5, True])
def test_a_number_outside_the_range_or_not_whole_is_refused(bad):
    plugins.register_setting('demo.port', 'Port', kind='int', default=8766,
                             minimum=1024, maximum=65535)
    with pytest.raises(plugins.PluginError):
        plugins.set_setting('demo.port', bad)

def test_a_stored_number_outside_the_range_reads_as_the_default():
    config_manager.cfg._global = {'plugin_settings': {'demo.port': 22}}
    plugins.register_setting('demo.port', 'Port', kind='int', default=8766,
                             minimum=1024, maximum=65535)
    assert plugins.get_setting('demo.port') == 8766

def test_bad_number_registrations_are_refused():
    with pytest.raises(plugins.PluginError):
        plugins.register_setting('demo.a', 'A', kind='int')
    with pytest.raises(plugins.PluginError):
        plugins.register_setting('demo.b', 'B', kind='int', default=5, minimum=10)
    with pytest.raises(plugins.PluginError):
        plugins.register_setting('demo.c', 'C', kind='colour', default=1)
