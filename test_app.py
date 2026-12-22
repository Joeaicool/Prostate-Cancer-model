"""Streamlit regression tests with synthetic values only."""
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class TestApp(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(Path(__file__).with_name("APP.py")), default_timeout=20).run()

    def results(self):
        self.assertFalse(self.app.exception)
        return [n.value for n in self.app.markdown if 'role="status"' in n.value]

    def check_result(self, verdict, probability, phrase):
        cards = self.results()
        self.assertEqual(len(cards), 1)
        card = cards[0]
        self.assertIn(f"<strong>{verdict}</strong>", card)
        self.assertIn(f"<b>{probability}</b>", card)
        self.assertIn(phrase, card)
        self.assertEqual(card.count("%"), 1)
        self.assertFalse(self.app.expander or self.app.table or self.app.get("plotly_chart"))
        visible = " ".join(n.value for n in [*self.app.markdown, *self.app.caption])
        for text in ("SHAP", "50% cutoff", "研究分界值", "个百分点", "模型提示", "模型显示", "模型未提示"):
            self.assertNotIn(text, visible)

    def test_assay_label_and_removed_caption(self):
        for language, field in [("中文", "CK_MB（项目待核实）"), ("English", "CK_MB (assay unverified)")]:
            self.app.selectbox[0].select(language).run()
            self.assertIn(field, self.app.number_input[1].label)
            captions = " ".join(n.value for n in self.app.caption)
            for old in ("适用于初诊前列腺增生", "按回车更新结果", "请填总 CK",
                        "For research in men initially", "Enter total CK", "Press Enter to update"):
                self.assertNotIn(old, captions)
            self.assertIn("3.64%", self.results()[0])

    def test_examples_and_language(self):
        app = self.app
        self.check_result("低风险", "3.64%", "低于 4")
        for i, text, p, note in [(4, "高风险", "86.36%", "超过 20"),
                                 (3, "高风险", "11.18%", "超过灰区上限"),
                                 (2, "低风险", "6.55%", "请重视"),
                                 (1, "低风险", "4.54%", "处于灰区"),
                                 (0, "低风险", "3.64%", "低于 4")]:
            app.button[i].click().run()
            self.check_result(text, p, note)
        self.assertIn("个人患癌概率", app.info[0].value)
        app.number_input[0].set_value(10.1).run()
        app.selectbox[0].select("English").run()
        self.check_result("Low risk", "5.83%", "above the gray zone")
        app.button[3].click().run()
        self.check_result("High risk", "11.18%", "Interpretation")
        app.selectbox[0].select("中文").run()
        self.check_result("高风险", "11.18%", "结果分析")

    def test_gray_zone_inclusive_and_high_tpsa(self):
        app = self.app
        for psa, band, score in [(3.999, "低于 4", "4.06%"), (4.0, "处于灰区", "4.06%"),
                                 (10.0, "处于灰区", "5.79%"), (10.001, "超过灰区上限", "5.79%")]:
            app.number_input[0].set_value(psa).run()
            self.check_result("低风险", score, band)
        app.number_input[0].set_value(21.0).run()
        self.check_result("高风险", "12.02%", "超过 20")
        app.number_input[2].set_value(120.0).run()
        self.check_result("低风险", "8.47%", "请重视")

    def test_score_rounding_near_cutoff(self):
        self.app.number_input[0].set_value(16.930).run()
        self.check_result("低风险", "8.9896%", "请重视")
        self.app.number_input[0].set_value(16.931).run()
        self.check_result("高风险", "8.9903%", "结果分析")

    def test_invalid_or_empty_values_hide_prior_result(self):
        app = self.app
        for idx, value in [(1, 10.), (0, 159.), (3, None), (2, 1720.)]:
            app.button[4].click().run()
            self.check_result("高风险", "86.36%", "超过 20")
            app.number_input[idx].set_value(value).run()
            self.assertFalse(self.results())
            self.assertTrue(app.warning if value is None else app.error)


if __name__ == "__main__":
    unittest.main()
