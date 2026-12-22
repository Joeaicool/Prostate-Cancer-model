"""Synthetic regression tests. Run with python -m unittest."""
import unittest

import numpy as np

from figure6_mlp import CUTOFF, FEATURES, REFERENCE, explain, predict, psa_response, GLOBAL_SHAP


def example(psa):
    return {"LDH": 203.0, "tPSA": psa, "RBC": 4.39, "CK_MB": 108.0}


class TestMLP(unittest.TestCase):
    def test_raw_to_probability(self):
        for psa, expected in [(2, 0.01294508205566169), (6, 0.022036739265025685),
                              (80, 0.6566588951502541)]:
            row = example(psa)
            self.assertAlmostEqual(predict(row), expected, places=12)
            self.assertEqual(predict(row) >= CUTOFF, psa == 80)
            baseline = predict(dict(zip(FEATURES, REFERENCE)))
            self.assertAlmostEqual(baseline + explain(row).sum(), expected, places=12)

    def test_archived_tpsa_response(self):
        self.assertAlmostEqual(GLOBAL_SHAP[0], 0.122835680575166, places=12)
        self.assertAlmostEqual(predict(example(5.1)) - predict(example(5)),
                               0.00025780692011518, places=13)
        self.assertAlmostEqual(predict(example(6)) - predict(example(5)),
                               0.00273506851382535, places=13)
        self.assertLess(predict(example(65)), CUTOFF)
        self.assertGreater(predict(example(66)), CUTOFF)
        for value in (0.05, 5.1, 66, 158.0):
            row = example(value)
            grid, p = psa_response(row)
            self.assertEqual(grid[0], 0.05)
            self.assertEqual(grid[-1], 158.0)
            self.assertAlmostEqual(p[grid == value].item(), predict(row), places=14)

    def test_inputs(self):
        for bad in [0, np.nan, np.inf, 158.01, -1]:
            with self.assertRaises(ValueError):
                predict(example(bad))
        with self.assertRaises(ValueError):
            predict({"tPSA": 5})
        self.assertTrue(np.isfinite(predict(example(0.05))))
        self.assertTrue(np.isfinite(predict(example(158))))

    def test_reference_has_no_effect(self):
        np.testing.assert_allclose(explain(dict(zip(FEATURES, REFERENCE))), 0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
