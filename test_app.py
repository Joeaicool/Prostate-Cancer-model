import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class TestApp(unittest.TestCase):
    def test_score_and_warnings(self):
        app = AppTest.from_file(str(Path(__file__).with_name("APP.py")), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "2.26%")
        for button, expected in [(2, "78.16%"), (1, "2.98%"), (0, "2.26%")]:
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
        self.assertEqual(app.metric[0].value, "78.16%")
        self.assertIn("高于", app.metric[1].value)
        app.number_input[0].set_value(None).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertTrue(app.warning)


if __name__ == "__main__":
    unittest.main()
