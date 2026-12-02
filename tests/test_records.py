"""Tests for the customer records database (add, edit, delete, search, import, restart).

Run from the project folder:   python -m unittest -v
"""
import contextlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from core import config, records
from core.model_service import ValidationError, get_service

ROOT = Path(__file__).resolve().parent.parent
A = dict(age=35, job="management", marital="married", education="secondary", default="no",
         balance=2500, housing="yes", loan="no", contact="cellular", day=15, month="mar",
         campaign=2, pdays=90, previous=2, poutcome="success")
B = dict(A, age=29, job="blue-collar", loan="yes", balance=50, month="may", campaign=4,
         pdays=-1, previous=0, poutcome="unknown")
C = dict(A, age=66, job="retired", housing="no", loan="no", balance=3000, month="oct",
         pdays=-1, previous=0, poutcome="unknown")


class FreshDatabase(unittest.TestCase):
    """Every test gets its own empty database file."""

    @classmethod
    def setUpClass(cls):
        cls.service = get_service()
        cls._old_path = config.DB_PATH

    @classmethod
    def tearDownClass(cls):
        config.DB_PATH = cls._old_path

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        config.DB_PATH = Path(self.temp.name) / "history.db"

    def tearDown(self):
        self.temp.cleanup()

    def add(self, name, details, notes=""):
        return records.add_record(self.service, name, notes, details)


class RecordTests(FreshDatabase):
    def test_add_and_read(self):
        saved = self.add("Ravi Sharma", A, "met at branch")
        self.assertEqual((saved["decision"], saved["score"]), ("CALL", 0.956))
        self.assertEqual((saved["name"], saved["notes"], saved["source"]), ("Ravi Sharma", "met at branch", "manual"))
        self.assertEqual(records.get_record(saved["id"])["job"], "management")
        self.assertEqual(records.count(), 1)

    def test_add_validation(self):
        with self.assertRaises(ValidationError) as ctx:
            records.add_record(self.service, "  ", "", dict(A, age=5, job="astronaut"))
        text = " ".join(ctx.exception.details)
        for word in ("Customer name", "Age", "astronaut"):
            self.assertIn(word, text)
        with self.assertRaises(ValidationError):
            records.add_record(self.service, "x" * 61, "", A)
        with self.assertRaises(ValidationError):
            records.add_record(self.service, "Name", "n" * 301, A)
        self.assertEqual(records.count(), 0)                 # nothing saved after errors

    def test_update_scores_again(self):
        saved = self.add("Ravi", A)
        changed = records.update_record(self.service, saved["id"], "Ravi S.", "new note", B)
        self.assertEqual((changed["decision"], changed["score"]), ("SKIP", 0.439))
        self.assertEqual((changed["name"], changed["notes"], changed["age"]), ("Ravi S.", "new note", 29))
        self.assertEqual(changed["created_at"], saved["created_at"])
        self.assertEqual(records.count(), 1)                 # edited, not duplicated

    def test_update_errors(self):
        saved = self.add("Ravi", A)
        with self.assertRaises(ValidationError):
            records.update_record(self.service, saved["id"], "", "", A)
        with self.assertRaises(ValidationError):
            records.update_record(self.service, 999, "Ghost", "", A)
        self.assertEqual(records.get_record(saved["id"])["name"], "Ravi")

    def test_delete(self):
        first, second = self.add("One", A), self.add("Two", B)
        self.assertTrue(records.delete_record(first["id"]))
        self.assertFalse(records.delete_record(first["id"]))
        self.assertIsNone(records.get_record(first["id"]))
        self.assertEqual([r["name"] for r in records.search_records()], ["Two"])
        self.assertEqual(records.delete_all(), 1)
        self.assertEqual(records.count(), 0)
        self.assertEqual(second["id"], 2)

    def test_search_and_filters(self):
        a, b, c = self.add("Ravi Sharma", A, "vip"), self.add("Anita Rao", B), self.add("Mohan Das", C)
        find = records.search_records
        self.assertEqual([r["name"] for r in find("anita")], ["Anita Rao"])
        self.assertEqual([r["name"] for r in find("VIP")], ["Ravi Sharma"])           # notes, any letter case
        self.assertEqual([r["name"] for r in find("retired")], ["Mohan Das"])         # job
        self.assertEqual([r["id"] for r in find(str(b["id"]))], [b["id"]])            # record number
        self.assertEqual({r["name"] for r in find(decisions=["CALL"])}, {"Ravi Sharma", "Mohan Das"})
        self.assertEqual([r["name"] for r in find(jobs=["blue-collar"])], ["Anita Rao"])
        self.assertEqual([r["name"] for r in find(months=["oct"])], ["Mohan Das"])
        self.assertEqual([r["name"] for r in find(age_range=(60, 100))], ["Mohan Das"])
        self.assertEqual([r["name"] for r in find(score_range=(0.9, 1.0))], ["Ravi Sharma"])
        self.assertEqual([r["name"] for r in find("a", decisions=["CALL"], age_range=(30, 70))],
                         ["Mohan Das", "Ravi Sharma"])                                # filters combine
        self.assertEqual(find("nobody"), [])
        self.assertEqual([r["name"] for r in find(sort="Name A-Z")], ["Anita Rao", "Mohan Das", "Ravi Sharma"])
        self.assertEqual(find(sort="Highest score")[0]["name"], "Ravi Sharma")
        self.assertEqual(find(sort="Oldest first")[0]["id"], a["id"])
        self.assertEqual(len(find(limit=2)), 2)
        self.assertEqual(sorted(records.distinct_values("job")), ["blue-collar", "management", "retired"])
        self.assertEqual(records.age_bounds(), (29, 66))
        self.assertEqual(c["decision"], "CALL")

    def test_search_text_is_safe(self):
        self.add("Ravi", A)
        self.assertEqual(records.search_records("'; DROP TABLE customers; --"), [])
        self.assertEqual(records.count(), 1)

    def test_data_survives_a_restart(self):
        saved = self.add("Ravi Sharma", A)
        code = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
                "from core import config, records; config.DB_PATH = Path(sys.argv[2]); "
                "r = records.search_records(); print(len(r), r[0]['name'], r[0]['decision'], r[0]['score'])")
        out = subprocess.run([sys.executable, "-c", code, str(ROOT), str(config.DB_PATH)],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.stdout.split(), ["1", "Ravi", "Sharma", "CALL", "0.956"], out.stderr)
        self.assertEqual(saved["id"], 1)

    def test_import_sample_file(self):
        frame = pd.read_csv(ROOT / "sample_customers.csv", sep=";")
        self.assertEqual(records.import_file(frame, self.service), 30)
        stats = records.stats()
        self.assertEqual((stats["total"], stats["call"], stats["skip"]), (30, 7, 23))
        self.assertEqual(records.search_records(sort="Oldest first")[0]["name"], "Imported customer 1")
        self.assertEqual(records.search_records(limit=1)[0]["source"], "csv import")

    def test_import_with_names_and_notes(self):
        frame = pd.DataFrame([dict(A, name="Ravi", notes="x"), dict(B, name="", notes="")])
        self.assertEqual(records.import_file(frame, self.service), 2)
        self.assertEqual([r["name"] for r in records.search_records(sort="Oldest first")],
                         ["Ravi", "Imported customer 2"])

    def test_import_bad_file_saves_nothing(self):
        bad = pd.DataFrame([A, dict(B, job="astronaut")])
        with self.assertRaises(ValidationError):
            records.import_file(bad, self.service)
        with self.assertRaises(ValidationError):
            records.import_file(pd.DataFrame([dict(A, name="n" * 80)]), self.service)
        with self.assertRaises(ValidationError):
            records.import_file(pd.DataFrame({"age": [30]}), self.service)
        self.assertEqual(records.count(), 0)

    def test_stats(self):
        empty = records.stats()
        self.assertEqual((empty["total"], empty["average_score"], empty["by_job"]), (0, 0, []))
        self.add("One", A), self.add("Two", B), self.add("Three", A)
        stats = records.stats()
        self.assertEqual((stats["total"], stats["call"], stats["skip"]), (3, 2, 1))
        self.assertEqual(stats["by_job"][0], {"job": "management", "customers": 2, "call": 2})
        self.assertEqual(sum(stats["score_bands"].values()), 3)
        self.assertEqual(stats["score_bands"]["0.8-1.0"], 2)
        self.assertAlmostEqual(stats["average_score"], round((0.956 * 2 + 0.439) / 3, 3), places=3)


class PageHelpers(FreshDatabase):
    """Helpers to run a page in a headless Streamlit (shared by the page tests)."""
    ARROW_WIDGETS = ["dataframe", "table", "altair_chart", "vega_lite_chart", "bar_chart", "line_chart",
                     "area_chart", "scatter_chart", "data_editor", "map", "plotly_chart", "pyplot"]

    def open_page(self, module="records"):
        script = f"import sys; sys.path.insert(0, r'{ROOT}')\nfrom views import {module}\n{module}.render()\n"
        with contextlib.ExitStack() as stack:
            for name in self.ARROW_WIDGETS:
                stack.enter_context(mock.patch.object(st, name, side_effect=RuntimeError(f"st.{name} needs pyarrow")))
            self._patches = stack.pop_all()
        self.addCleanup(self._patches.close)
        at = AppTest.from_string(script, default_timeout=90).run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        return at

    @staticmethod
    def press(at, label):
        [b for b in at.button if b.label == label][0].click().run()

    def check_ok(self, at):
        self.assertFalse(at.exception, [e.value for e in at.exception])

    def table_text(self, at):
        return " ".join(m.value for m in at.markdown if "tbl" in m.value)


class RecordsPageTests(PageHelpers):
    """Use the Customer records page like a person would."""

    def test_empty_database_message(self):
        at = self.open_page()
        self.assertTrue(any("No customers saved yet" in i.value for i in at.info))

    def test_add_then_see_it_in_the_table(self):
        at = self.open_page()
        at.text_input(key="add0_name").input("Ravi Sharma")
        self.press(at, "Save customer")
        self.check_ok(at)
        self.assertEqual(records.count(), 1)
        self.assertTrue(any("Saved 'Ravi Sharma' as record #1" in s.value for s in at.success))
        self.assertIn("Ravi Sharma", self.table_text(at))                # shown immediately
        self.assertEqual(records.get_record(1)["age"], 40)               # the form default was used
        self.assertEqual(at.text_input(key="add1_name").value, "")       # form is empty again

    def test_add_uses_the_typed_values(self):
        at = self.open_page()
        at.text_input(key="add0_name").input("Anita Rao")
        at.number_input(key="add0_age").set_value(29)
        at.number_input(key="add0_balance").set_value(50)
        at.selectbox(key="add0_job").select("blue-collar")
        at.selectbox(key="add0_loan").select("yes")
        at.number_input(key="add0_campaign").set_value(4)
        at.selectbox(key="add0_month").select("may")
        at.selectbox(key="add0_marital").select("married")
        at.selectbox(key="add0_education").select("secondary")
        at.selectbox(key="add0_housing").select("yes")
        at.number_input(key="add0_pdays").set_value(-1)
        at.number_input(key="add0_day").set_value(15)
        at.number_input(key="add0_previous").set_value(0)
        self.press(at, "Save customer")
        saved = records.get_record(1)
        self.assertEqual((saved["age"], saved["job"], saved["balance"], saved["loan"]), (29, "blue-collar", 50, "yes"))
        self.assertEqual((saved["decision"], saved["score"]), ("SKIP", 0.439))   # same as Customer B

    def test_add_without_a_name_shows_an_error(self):
        at = self.open_page()
        self.press(at, "Save customer")
        self.assertTrue(any("Nothing was saved" in e.value for e in at.error))
        self.assertEqual(records.count(), 0)

    def test_edit_a_record(self):
        self.add("Ravi", A)
        at = self.open_page()
        self.assertEqual(at.selectbox(key="edit_pick").value, 1)
        key = f"edit1_{records.get_record(1)['updated_at']}"
        at.text_input(key=f"{key}_name").input("Ravi Kumar")
        at.number_input(key=f"{key}_balance").set_value(10)
        at.selectbox(key=f"{key}_loan").select("yes")
        at.selectbox(key=f"{key}_job").select("blue-collar")
        at.number_input(key=f"{key}_age").set_value(29)
        at.number_input(key=f"{key}_campaign").set_value(4)
        at.selectbox(key=f"{key}_month").select("may")
        at.number_input(key=f"{key}_pdays").set_value(-1)
        at.number_input(key=f"{key}_previous").set_value(0)
        at.selectbox(key=f"{key}_poutcome").select("unknown")
        self.press(at, "Save changes")
        self.check_ok(at)
        saved = records.get_record(1)
        self.assertEqual((saved["name"], saved["balance"], saved["job"], saved["age"]), ("Ravi Kumar", 10, "blue-collar", 29))
        self.assertEqual(saved["decision"], "SKIP")                      # scored again with the new values
        self.assertTrue(any("Record #1 updated" in s.value for s in at.success))
        self.assertIn("Ravi Kumar", self.table_text(at))
        self.assertEqual(records.count(), 1)

    def test_edit_with_blank_name_is_refused(self):
        self.add("Ravi", A)
        at = self.open_page()
        key = f"edit1_{records.get_record(1)['updated_at']}"
        at.text_input(key=f"{key}_name").input("")
        self.press(at, "Save changes")
        self.assertTrue(any("Customer name" in w.value for w in at.markdown))
        self.assertEqual(records.get_record(1)["name"], "Ravi")

    def test_delete_needs_confirmation(self):
        self.add("Ravi", A)
        self.add("Anita", B)
        at = self.open_page()
        self.press(at, "Delete this record")
        self.assertTrue(any("cannot be undone" in w.value for w in at.warning))
        self.assertEqual(records.count(), 2)                              # not deleted yet
        self.press(at, "Cancel")
        self.assertEqual(records.count(), 2)
        self.press(at, "Delete this record")
        self.press(at, "Yes, delete it")
        self.check_ok(at)
        self.assertEqual(records.count(), 1)
        self.assertIsNone(records.get_record(2))                          # newest (#2) was the one shown
        self.assertTrue(any("was deleted" in s.value for s in at.success))
        self.assertNotIn("Anita", self.table_text(at))

    def test_delete_all_needs_the_word(self):
        self.add("Ravi", A)
        at = self.open_page()
        self.press(at, "Delete all records")
        self.assertTrue(any("DELETE" in e.value for e in at.error))
        self.assertEqual(records.count(), 1)
        at.text_input(key="delete_all_text").input("DELETE")
        self.press(at, "Delete all records")
        self.check_ok(at)
        self.assertEqual(records.count(), 0)

    def test_search_and_filters_on_the_page(self):
        self.add("Ravi Sharma", A)
        self.add("Anita Rao", B)
        self.add("Mohan Das", C)
        at = self.open_page()
        for text, expected in (("anita", {"Anita Rao"}), ("retired", {"Mohan Das"}), ("zzz", set())):
            at.text_input(key="f_text").input(text).run()
            self.check_ok(at)
            shown = self.table_text(at)
            for name in ("Ravi Sharma", "Anita Rao", "Mohan Das"):
                self.assertEqual(name in shown, name in expected, (text, name))
        self.assertTrue(any("No record matches" in w.value for w in at.warning))
        at.text_input(key="f_text").input("").run()
        at.multiselect(key="f_decision").select("SKIP").run()
        self.assertIn("Anita Rao", self.table_text(at))
        self.assertNotIn("Ravi Sharma", self.table_text(at))
        at.multiselect(key="f_decision").unselect("SKIP").run()
        at.selectbox(key="f_sort").select("Name A-Z").run()
        shown = self.table_text(at)
        self.assertLess(shown.index("Anita Rao"), shown.index("Mohan Das"))

    def test_import_page_checks_the_file(self):
        at = self.open_page()
        self.assertTrue(any("Choose a CSV file" in i.value for i in at.info))

    def test_home_shows_database_numbers(self):
        self.add("Ravi", A)
        self.add("Anita", B)
        at = self.open_page("home")
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("Your customer database", " ".join(s.value for s in at.subheader))
        self.assertIn("Records saved", text)
        self.assertIn("Saved customers by job", " ".join(s.value for s in at.subheader))

    def test_score_page_can_save_a_customer(self):
        at = self.open_page("score")
        self.press(at, "Customer A (earlier campaign succeeded)")
        self.press(at, "Score this customer")
        at.text_input[0].input("Ravi Sharma")
        self.press(at, "Save to Customer records")
        self.check_ok(at)
        saved = records.get_record(1)
        self.assertEqual((saved["name"], saved["decision"], saved["score"], saved["source"]),
                         ("Ravi Sharma", "CALL", 0.956, "score page"))

    def test_score_page_save_needs_a_name(self):
        at = self.open_page("score")
        self.press(at, "Score this customer")
        self.press(at, "Save to Customer records")
        self.assertTrue(any("Customer name" in m.value for m in at.markdown))
        self.assertEqual(records.count(), 0)

    def test_rank_page_can_save_the_file(self):
        at = self.open_page("rank")
        self.press(at, "Save these 30 customers to Customer records")
        self.check_ok(at)
        self.assertEqual(records.count(), 30)


if __name__ == "__main__":
    unittest.main()
