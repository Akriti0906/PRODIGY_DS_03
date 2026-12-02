"""Tests for the real outcome of a customer and for the pages that use your database.

Run from the project folder:   python -m unittest -v
"""
import sqlite3
import unittest
from contextlib import closing

import pandas as pd

from core import config, datasource, metrics, records
from core.model_service import ValidationError
from tests.test_records import A, B, FreshDatabase, PageHelpers, ROOT


def bank_rows(count, start=0):
    """Real rows of bank.csv (with y and duration, as in the original file)."""
    return pd.read_csv(ROOT / "bank.csv", sep=";").iloc[start:start + count]


class OutcomeTests(FreshDatabase):
    def test_outcome_is_saved_and_checked(self):
        saved = records.add_record(self.service, "Ravi", "", A, outcome="yes")
        self.assertEqual(saved["outcome"], "yes")
        self.assertEqual(self.add("Anita", B)["outcome"], "unknown")             # default
        with self.assertRaises(ValidationError) as ctx:
            records.add_record(self.service, "Bad", "", A, outcome="maybe")
        self.assertIn("Actual outcome", " ".join(ctx.exception.details))
        self.assertEqual(records.count(), 2)

    def test_outcome_can_be_edited_and_filtered(self):
        saved = records.add_record(self.service, "Ravi", "", A, outcome="yes")
        other = self.add("Anita", B)
        changed = records.update_record(self.service, saved["id"], "Ravi", "", A, outcome="no")
        self.assertEqual(changed["outcome"], "no")
        self.assertEqual([r["name"] for r in records.search_records(outcomes=["no"])], ["Ravi"])
        self.assertEqual([r["name"] for r in records.search_records(outcomes=["unknown"])], ["Anita"])
        self.assertEqual(records.get_record(other["id"])["outcome"], "unknown")

    def test_old_database_without_the_outcome_column_is_upgraded(self):
        with closing(sqlite3.connect(config.DB_PATH)) as conn, conn:    # a database made by the previous version
            columns = ", ".join(f'"{n}" {"TEXT" if n in records.TEXT_FIELDS else "INTEGER"} NOT NULL'
                                for n in records.FIELD_NAMES)
            conn.execute(f"CREATE TABLE customers (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, "
                         f"notes TEXT NOT NULL DEFAULT '', {columns}, score REAL NOT NULL, decision TEXT NOT NULL, "
                         "source TEXT NOT NULL DEFAULT 'manual', created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
            values = [30, "unemployed", "married", "primary", "no", 1787, "no", "no", "cellular", 19, "oct", 1, -1, 0, "unknown"]
            conn.execute("INSERT INTO customers (name, notes, " + ", ".join(f'"{n}"' for n in records.FIELD_NAMES) +
                         ", score, decision, source, created_at, updated_at) VALUES ('Old customer', '', " +
                         ", ".join("?" * 15) + ", 0.5, 'SKIP', 'manual', 'x', 'x')", values)
        self.assertEqual(records.count(), 1)                     # old record is still there
        self.assertEqual(records.get_record(1)["outcome"], "unknown")
        self.assertEqual(records.add_record(self.service, "New", "", A, outcome="yes")["id"], 2)

    def test_import_with_y_column(self):
        added = records.import_file(bank_rows(150), self.service)           # y and duration come from bank.csv
        stats = records.stats()
        self.assertEqual((added, stats["known_outcome"]), (150, 150))
        self.assertEqual(stats["subscribed"], int((bank_rows(150)["y"] == "yes").sum()))
        frame = records.labeled_frame()
        self.assertEqual(list(frame.columns), records.FIELD_NAMES + ["y"])
        self.assertEqual(len(frame), 150)
        self.assertNotIn("duration", frame.columns)

    def test_import_with_outcome_column_and_blank(self):
        frame = pd.DataFrame([dict(A, outcome="yes"), dict(B, outcome=""), dict(A, outcome="NO")])
        records.import_file(frame, self.service)
        self.assertEqual([r["outcome"] for r in records.search_records(sort="Oldest first")], ["yes", "unknown", "no"])

    def test_import_with_bad_outcome_saves_nothing(self):
        with self.assertRaises(ValidationError) as ctx:
            records.import_file(pd.DataFrame([dict(A, y="yes"), dict(B, y="maybe")]), self.service)
        self.assertIn("must be yes, no or unknown", " ".join(ctx.exception.details))
        self.assertEqual(records.count(), 0)

    def test_file_without_outcome_gives_unknown(self):
        records.import_file(pd.read_csv(ROOT / "sample_customers.csv", sep=";"), self.service)
        self.assertEqual(records.stats()["known_outcome"], 0)
        self.assertEqual(len(records.labeled_frame()), 0)


class DataSourceTests(FreshDatabase):
    def test_empty_database_shows_bank_csv(self):
        source = datasource.choose(self.service)
        self.assertFalse(source.using_database)
        self.assertEqual(source.summary["rows"], 4521)
        self.assertEqual(source.evaluation["confusion"], {"tn": 645, "fp": 156, "fn": 58, "tp": 46})
        self.assertEqual(source.note, "")

    def test_too_few_known_customers_keep_bank_csv(self):
        records.import_file(bank_rows(datasource.MIN_KNOWN - 1), self.service)
        source = datasource.choose(self.service)
        self.assertFalse(source.using_database)
        self.assertIn("99 customers with a known outcome", source.note)

    def test_enough_known_customers_switch_to_the_database(self):
        records.import_file(bank_rows(150), self.service)
        source = datasource.choose(self.service)
        self.assertTrue(source.using_database)
        self.assertEqual(source.summary["rows"], 150)
        self.assertIsNone(source.summary["median_duration_seconds"])        # duration is not stored
        self.assertEqual(source.summary["subscribed"], int((bank_rows(150)["y"] == "yes").sum()))
        ev = source.evaluation
        self.assertEqual(ev["test_rows"], 150)
        self.assertEqual(sum(ev["confusion"].values()), 150)
        self.assertEqual(source.cost_benefit()["strategies"][1]["calls"], 150)
        self.assertFalse(datasource.choose(self.service, use_database=False).using_database)   # switch off

    def test_database_numbers_are_counted_from_the_data(self):
        """Import the whole of bank.csv: the evaluation must equal the model run on all 4,521 rows."""
        records.import_file(pd.read_csv(ROOT / "bank.csv", sep=";"), self.service)
        source = datasource.choose(self.service)
        full = metrics.evaluate_frame(self.service, metrics.load_dataset())
        self.assertEqual(source.evaluation, full)
        self.assertEqual(source.evaluation["flagged"], 995)
        self.assertEqual(source.summary["subscribe_rate"], 11.5)

    def test_unknown_outcomes_are_not_used(self):
        records.import_file(bank_rows(120), self.service)
        for i in range(30):                                      # 30 customers without an outcome
            self.add(f"No outcome {i}", A)
        self.assertEqual(datasource.choose(self.service).summary["rows"], 120)


class PagesUseTheDatabase(PageHelpers):
    def test_pages_show_bank_csv_without_data(self):
        for page in ("home", "insights", "models"):
            at = self.open_page(page)
            text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
            self.assertIn("Original bank.csv", text, page)

    def test_home_uses_the_database(self):
        records.import_file(bank_rows(150), self.service)
        at = self.open_page("home")
        text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
        self.assertIn("My database (150 customers with a known outcome)", text)
        self.assertIn("150", text)
        self.assertNotIn("4,521 customers", text)

    def test_home_explains_why_bank_csv_is_shown(self):
        records.import_file(bank_rows(40), self.service)
        at = self.open_page("home")
        self.assertTrue(any("At least 100 are needed" in i.value for i in at.info))

    def test_insights_uses_the_database(self):
        records.import_file(bank_rows(150), self.service)
        at = self.open_page("insights")
        text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
        self.assertIn("My database", text)
        self.assertIn("not stored in your database", text)          # no call-length cards
        for option in at.selectbox[0].options:                       # every grouping still works
            at.selectbox[0].select(option).run()
            self.check_ok(at)

    def test_models_uses_the_database(self):
        records.import_file(bank_rows(150), self.service)
        at = self.open_page("models")
        self.assertTrue(any("My database" in c.value for c in at.caption))
        self.assertTrue(any("already seen many of them" in i.value for i in at.info))
        self.assertTrue(any("customers with a known outcome" in c.value or "Customers with a known outcome" in c.value
                            for c in at.caption))

    def test_add_with_outcome_on_the_page(self):
        at = self.open_page()
        at.text_input(key="add0_name").input("Ravi")
        at.selectbox(key="add0_outcome").select("yes")
        self.press(at, "Save customer")
        self.check_ok(at)
        self.assertEqual(records.get_record(1)["outcome"], "yes")
        self.assertTrue(any("1 customers have a known outcome" in c.value for c in at.caption))

    def test_edit_outcome_on_the_page(self):
        self.add("Ravi", A)
        at = self.open_page()
        key = f"edit1_{records.get_record(1)['updated_at']}"
        at.selectbox(key=f"{key}_outcome").select("no")
        self.press(at, "Save changes")
        self.check_ok(at)
        self.assertEqual(records.get_record(1)["outcome"], "no")


if __name__ == "__main__":
    unittest.main()
