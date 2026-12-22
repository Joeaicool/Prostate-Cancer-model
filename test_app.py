"""Streamlit checks with synthetic inputs only."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from streamlit.testing.v1 import AppTest


class TestApp(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(Path(__file__).with_name("APP.py")), default_timeout=20).run()

    def results(self):
        self.assertFalse(self.app.exception)
        return [node.value for node in self.app.markdown if 'role="status"' in node.value]

    def check_result(self, verdict, probability):
        cards = self.results()
        self.assertEqual(len(cards), 1)
        self.assertIn(f"<strong>{verdict}</strong>", cards[0])
        self.assertIn(f"<b>{probability}</b>", cards[0])
        self.assertEqual(cards[0].count("%"), 1)
        self.assertFalse(self.app.expander or self.app.table or self.app.get("plotly_chart"))
        content = " ".join(n.value for n in [*self.app.markdown, *self.app.caption])
        for text in ("SHAP", "50% cutoff", "研究分界值", "个百分点", "Changing only"):
            self.assertNotIn(text, content)

    def test_examples_and_language(self):
        app = self.app
        self.check_result("模型未提示高风险", "1.29%")
        for i, text, p in [(3, "模型提示高风险", "65.67%"), (2, "模型未提示高风险", "4.80%"),
                           (1, "模型未提示高风险", "2.20%"), (0, "模型未提示高风险", "1.29%")]:
            app.button[i].click().run()
            self.check_result(text, p)
        app.number_input[0].set_value(10.1).run()
        app.selectbox[0].select("English").run()
        self.check_result("Model did not flag high risk", "3.78%")
        self.assertIn("above the gray zone", app.warning[0].value)
        app.button[3].click().run()
        self.check_result("Model flags high risk", "65.67%")
        app.number_input[2].set_value(120.98).run()
        self.check_result("Model did not flag high risk", "35.28%")
        app.selectbox[0].select("中文").run()
        self.check_result("模型未提示高风险", "35.28%")

    def test_gray_zone_and_elevated_psa_are_separate_from_predictions(self):
        app = self.app
        for psa, band, score in [(3.99, None, "1.69%"), (4.0, "处于灰区", "1.69%"),
                                 (10.0, "处于灰区", "3.73%"), (10.001, "超过灰区上限", "3.73%"),
                                 (12.0, "超过灰区上限", "4.80%")]:
            app.number_input[0].set_value(psa).run()
            self.check_result("模型未提示高风险", score)
            self.assertEqual(len(app.warning), int(band is not None))
            if band:
                self.assertIn(band, app.warning[0].value)
        app.number_input[0].set_value(80.0).run()
        self.assertIn("超过灰区上限", app.warning[0].value)
        self.check_result("模型提示高风险", "65.67%")

    def test_cutoff_does_not_use_rounded_percent(self):
        for psa, flag, score in [(65.91, False, "49.99%"), (65.916, False, "&lt;50.00%"),
                                 (65.92, True, "50.00%"), (66.0, True, "50.09%")]:
            self.app.number_input[0].set_value(psa).run()
            self.check_result("模型提示高风险" if flag else "模型未提示高风险", score)

    def test_archived_predict_behavior_at_an_exact_tie(self):
        # Verified with the saved MLP's own label decoder. These are simulated
        # raw probabilities for a boundary that may never occur in real inputs.
        for raw, flag in [(np.nextafter(0.5, 0), False), (0.5, False),
                          (np.nextafter(0.5, 1), True)]:
            with patch("figure6_mlp.predict", return_value=raw):
                self.app.run()
                self.check_result("模型提示高风险" if flag else "模型未提示高风险",
                                  "&lt;50.00%" if raw < .5 else "50.00%")

    def test_invalid_or_empty_values_hide_prior_result(self):
        app = self.app
        app.button[3].click().run()
        self.check_result("模型提示高风险", "65.67%")
        for idx, value in [(1, 10.0), (0, 159.0), (3, None)]:
            app.number_input[idx].set_value(value).run()
            self.assertFalse(self.results())
            self.assertTrue(app.warning if value is None else app.error)
            app.button[0].click().run()
            self.check_result("模型未提示高风险", "1.29%")


if __name__ == "__main__":
    unittest.main()
