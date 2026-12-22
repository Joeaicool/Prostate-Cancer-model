import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class TestApp(unittest.TestCase):
    def test_displayed_changes(self):
        app = AppTest.from_file(str(Path(__file__).with_name("APP.py")), default_timeout=20).run()
        app.number_input[0].set_value(5.0).run()
        self.assertEqual(app.metric[0].value, "1.93%")
        notes = ' '.join(c.value for c in app.caption)
        self.assertIn("+0.026 pp", notes)
        self.assertIn("+0.274 pp", notes)
        self.assertIn("MLP-Fig6-20260323", notes)
        for psa, score in [(65.0, "49.02%"), (66.0, "50.09%"), (158.0, "98.06%")]:
            app.number_input[0].set_value(psa).run()
            self.assertEqual(app.metric[0].value, score)
            self.assertFalse(app.exception)
        self.assertNotIn("+1 ng/mL", ' '.join(c.value for c in app.caption))

    def test_score_and_warnings(self):
        app = AppTest.from_file(str(Path(__file__).with_name("APP.py")), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "1.29%")
        for button, expected in [(2, "65.67%"), (1, "2.20%"), (0, "1.29%")]:
            app.button[button].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, expected)
            self.assertEqual(bool(app.warning), button == 1)
        for value in [3.99, 4.0, 10.0, 10.01]:
            app.number_input[0].set_value(value).run()
            self.assertEqual(bool(app.warning), 4 <= value <= 10)
        app.number_input[1].set_value(10.0).run()
        self.assertTrue(app.error)
        self.assertFalse(app.metric)
        app.button[2].click().run()
        app.selectbox[0].select("中文").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "65.67%")
        self.assertIn("高于", app.metric[1].value)
        app.number_input[0].set_value(None).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertTrue(app.warning)


if __name__ == "__main__":
    unittest.main()
