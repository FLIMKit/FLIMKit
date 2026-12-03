import matplotlib

from flimkit import mpl_backend

def test_no_display_keeps_the_current_backend(monkeypatch):
    # on a machine without a display every interactive backend refuses to load
    def refuse(name, *args, **kwargs):
        raise ImportError('Cannot load backend ' + repr(name) + ', headless is running')
    monkeypatch.setattr(matplotlib, 'use', refuse)
    monkeypatch.setattr(mpl_backend, '_selected', None)
    assert mpl_backend.select_backend() == matplotlib.get_backend()
