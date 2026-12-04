import unittest
try:
    from flimkit.UI.gui import _UIBuilder as Gui
except:
    Gui = None

class TestSummaryRows(unittest.TestCase):
    def test_rise_chi2_without_taus(self):
        if Gui is None:
            self.skipTest('gui not importable')
        rows = Gui._extract_summary_rows(None, {'rise_chi2_per_bin_pearson': 1.5})
        self.assertIn(('χ² per bin (rise) Pearson', '1.5000', ''), rows)

if __name__ == '__main__':
    unittest.main()
