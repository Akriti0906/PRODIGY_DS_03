"""Tests for the backend logic (core/) and for every dashboard page.

Run from the project folder:   python -m unittest -v
"""
import contextlib
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from core import config, database, metrics, ranking
from core.model_service import ValidationError, get_service

A = dict(age=35, job="management", marital="married", education="secondary", default="no",
         balance=2500, housing="yes", loan="no", contact="cellular", day=15, month="mar",
         campaign=2, pdays=90, previous=2, poutcome="success")
B = dict(A, age=29, job="blue-collar", loan="yes", balance=50, month="may", campaign=4,
         pdays=-1, previous=0, poutcome="unknown")
ROOT = Path(__file__).resolve().parent.parent


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        config.DB_PATH = Path(cls.temp.name) / "history.db"      # never touch the real history
        cls.service = get_service()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_model_shape(self):
        self.assertEqual(self.service.model.get_depth(), 5)
        self.assertEqual(self.service.model.get_n_leaves(), 25)
        self.assertEqual(len(self.service.features), 15)
        self.assertNotIn("duration", self.service.features)

    def test_scoring_matches_demo(self):
        a = self.service.score_customer(self.service.validate_customer(A))
        b = self.service.score_customer(self.service.validate_customer(B))
        self.assertEqual((a["decision"], b["decision"]), ("CALL", "SKIP"))
        self.assertAlmostEqual(a["score"], 0.956, places=3)
        self.assertAlmostEqual(b["score"], 0.439, places=3)
        self.assertTrue(a["reasons"])

    def test_repeatable(self):
        clean = self.service.validate_customer(A)
        self.assertEqual(self.service.score_customer(clean)["score"], self.service.score_customer(clean)["score"])

    def test_validation_messages(self):
        bad = dict(A, age="abc", job="astronaut", balance=99999999)
        del bad["loan"]
        with self.assertRaises(ValidationError) as ctx:
            self.service.validate_customer(bad)
        text = " ".join(ctx.exception.details)
        for word in ("whole number", "astronaut", "between", "required"):
            self.assertIn(word, text)
        with self.assertRaises(ValidationError):
            self.service.validate_customer(None)

    def test_rank_sample(self):
        frame = ranking.read_customer_file((ROOT / "sample_customers.csv").read_bytes())
        out = ranking.rank_customers(frame, self.service)
        self.assertEqual((out["summary"]["total"], out["summary"]["call"]), (30, 7))
        scores = list(out["frame"]["score"])
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_rank_errors(self):
        with self.assertRaises(ValidationError) as ctx:
            ranking.rank_customers(pd.DataFrame({"age": [1], "job": ["x"]}), self.service)
        self.assertIn("Missing column", " ".join(ctx.exception.details))
        text = (ROOT / "sample_customers.csv").read_text().replace("management", "astronaut", 1)
        with self.assertRaises(ValidationError) as ctx:
            ranking.rank_customers(ranking.read_customer_file(text.encode()), self.service)
        self.assertIn("astronaut", " ".join(ctx.exception.details))
        with self.assertRaises(ValidationError):
            ranking.read_customer_file(b"not a csv")

    def test_metrics_match_report(self):
        ev = metrics.test_evaluation(self.service)
        c = ev["confusion"]
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (46, 156, 58, 645))
        self.assertEqual(ev["flagged"], 202)
        data = metrics.dataset_summary()
        self.assertEqual((data["rows"], data["subscribe_rate"]), (4521, 11.5))
        cost = metrics.cost_benefit(self.service)
        profits = {s["strategy"]: s["profit"] for s in cost["strategies"]}
        self.assertEqual(profits["Call everyone"], 1715)
        self.assertEqual(profits["Call only customers the model flags"], 1750)
        self.assertEqual(cost["break_even_call_cost"], 4.95)
        self.assertEqual(len(metrics.model_comparison()), 4)

    def test_history(self):
        database.clear()
        database.add_score(A, 0.956, "CALL")
        database.add_score(B, 0.439, "SKIP")
        self.assertEqual(database.stats()["total"], 2)
        self.assertEqual(database.list_scores(1)[0]["decision"], "SKIP")
        database.clear()
        self.assertEqual(database.stats()["total"], 0)


class PageTests(unittest.TestCase):
    """Run each page in a headless Streamlit and check that it shows no error."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        config.DB_PATH = Path(cls.temp.name) / "history.db"

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    # Streamlit tables and charts need pyarrow, which some Windows security policies block.
    # The dashboard must not use them, so these tests make any such call fail.
    ARROW_WIDGETS = ["dataframe", "table", "altair_chart", "vega_lite_chart", "bar_chart", "line_chart",
                     "area_chart", "scatter_chart", "data_editor", "map", "plotly_chart", "pyplot"]

    def run_page(self, module, setup=None):
        script = f"import sys; sys.path.insert(0, r'{ROOT}')\nfrom views import {module}\n{module}.render()\n"
        with contextlib.ExitStack() as stack:
            for name in self.ARROW_WIDGETS:
                stack.enter_context(mock.patch.object(st, name, side_effect=RuntimeError(f"st.{name} needs pyarrow")))
            at = AppTest.from_string(script, default_timeout=90).run()
            if setup:
                setup(at)
        self.assertFalse(at.exception, [e.value for e in at.exception])
        return at

    def test_home(self):
        at = self.run_page("home")
        self.assertTrue(any("4,521" in m.value for m in at.markdown))

    def test_insights(self):
        at = self.run_page("insights")
        self.assertTrue(any("Be careful" in w.value for w in at.warning))

    def test_insights_every_grouping(self):
        def pick_each(at):
            for option in at.selectbox[0].options:
                at.selectbox[0].select(option).run()
                self.assertFalse(at.exception, option)
        self.run_page("insights", setup=pick_each)

    def test_models(self):
        self.run_page("models")

    def test_rank_uses_sample(self):
        at = self.run_page("rank")
        self.assertTrue(any("Customers scored" in m.value for m in at.markdown))

    def test_score_page_flow(self):
        def score_example_a(at):
            at.button[0].click().run()                                   # load example Customer A
            [b for b in at.button if b.label == "Score this customer"][0].click().run()
            self.assertTrue(any("CALL" in m.value and "0.956" in m.value for m in at.markdown))
            at.button[1].click().run()                                   # load example Customer B
            [b for b in at.button if b.label == "Score this customer"][0].click().run()
            self.assertTrue(any("SKIP" in m.value for m in at.markdown))
        self.run_page("score", setup=score_example_a)


if __name__ == "__main__":
    unittest.main()
