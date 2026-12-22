"""Reference values from the locked, calibrated sklearn pipeline on synthetic inputs."""
import unittest

import numpy as np

from index_risk import BOUNDS, CUTOFF, FEATURES, VERSION, high_risk, predict


def example(psa, ck=108.0, ldh=203.0, rbc=4.39):
    return {"LDH": ldh, "tPSA": psa, "RBC": rbc, "CK_MB": ck}


class TestMLP(unittest.TestCase):
    def test_frozen_model(self):
        self.assertEqual(VERSION, "BPH-MLP-index-Youden-v1")
        self.assertEqual(FEATURES, ("tPSA", "CK_MB", "LDH", "RBC"))
        for psa, p in [(2, 0.03644612227101181), (6, 0.045396910000977786),
                       (12, 0.06546604931401304), (20, 0.11181097116548476),
                       (80, 0.8635912530126799)]:
            self.assertAlmostEqual(predict(example(psa)), p, places=12)

    def test_cutoff(self):
        self.assertEqual(CUTOFF, 0.089898393557292)
        self.assertFalse(high_risk(np.nextafter(CUTOFF, 0)))
        self.assertTrue(high_risk(CUTOFF))
        self.assertTrue(high_risk(np.nextafter(CUTOFF, 1)))
        self.assertFalse(high_risk(predict(example(16.930))))
        self.assertTrue(high_risk(predict(example(16.931))))

    def test_no_psa_override(self):
        self.assertTrue(high_risk(predict(example(10, 60, 300, 3.5))))
        self.assertFalse(high_risk(predict(example(10))))
        self.assertTrue(high_risk(predict(example(21))))
        self.assertFalse(high_risk(predict(example(21, ldh=120))))

    def test_invalid_and_edge_inputs(self):
        for key, (low, high) in BOUNDS.items():
            for bad in [low - .01, high + .01, np.inf, np.nan, None]:
                with self.assertRaises(ValueError):
                    predict({**example(5), key: bad})
            for v in (low, high):
                self.assertTrue(0 < predict({**example(5), key: v}) < 1)
        with self.assertRaises(ValueError):
            predict({"tPSA": 5})


if __name__ == "__main__":
    unittest.main()
