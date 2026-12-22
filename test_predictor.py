"""Synthetic regression tests. Run with python -m unittest."""
import unittest

import numpy as np

from predictor import CUTOFF, FEATURES, REFERENCE, explain, predict


def example(psa):
    return {"LDH": 203.0, "tPSA": psa, "RBC": 4.39, "CK_MB": 108.0}


class TestMLP(unittest.TestCase):
    def test_raw_to_probability(self):
        for psa, expected in [(2, 0.022571901620071406), (6, 0.02984117208339488),
                              (80, 0.7816208700513678)]:
            row = example(psa)
            self.assertAlmostEqual(predict(row), expected, places=12)
            self.assertEqual(predict(row) >= CUTOFF, psa == 80)
            baseline = predict(dict(zip(FEATURES, REFERENCE)))
            self.assertAlmostEqual(baseline + explain(row).sum(), expected, places=12)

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
