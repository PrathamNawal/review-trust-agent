"""One visitor's API key must never reach another visitor of the same running app."""

import os
import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "dashboard" / "app.py")


def open_app():
    app = AppTest.from_file(APP, default_timeout=90)
    app.run()
    return app


def box(app, env_name):
    return next(t for t in app.sidebar.text_input if t.key == f"key_{env_name}")


class VisitorKeyTests(unittest.TestCase):
    def test_key_stays_in_its_own_session(self):
        first = open_app()
        box(first, "GROQ_API_KEY").input("first-visitor-secret").run()
        self.assertEqual(first.session_state["visitor_api_keys"]["GROQ_API_KEY"], "first-visitor-secret")
        self.assertNotIn("first-visitor-secret", os.environ.values())
        second = open_app()
        self.assertEqual(box(second, "GROQ_API_KEY").value, "")

    def test_host_key_is_never_shown(self):
        os.environ["TYPESAFE_API_KEY"] = "host-secret"
        try:
            self.assertEqual(box(open_app(), "TYPESAFE_API_KEY").value, "")
        finally:
            del os.environ["TYPESAFE_API_KEY"]


if __name__ == "__main__":
    unittest.main()
