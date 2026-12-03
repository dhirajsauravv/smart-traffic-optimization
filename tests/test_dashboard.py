"""Render each dashboard view using Streamlit's in-process test harness."""
import unittest
from src.utils.config import ROOT
from streamlit.testing.v1 import AppTest

class DashboardTests(unittest.TestCase):
    def test_navigation(self):
        at=AppTest.from_file(str(ROOT/"dashboard/app.py")).run(timeout=30)
        self.assertEqual(list(at.exception),[])

    def test_pages(self):
        for name in ("overview","live","analytics","models","comparison","configuration"):
            with self.subTest(page=name):
                at=AppTest.from_string(f"from dashboard.pages.views import {name}\n{name}()").run(timeout=30)
                self.assertEqual(list(at.exception),[])
                if name=="live":
                    at.radio[0].set_value("Recorded observations").run()
                    self.assertEqual(list(at.exception),[])

