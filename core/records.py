"""Customer records: the part of the database that YOU manage from the dashboard.

Table `customers` (SQLite, same file as the score history). Every record has a name, the 15
customer details, and the model's score and CALL/SKIP decision. The score is calculated again
every time a record is added or edited, so the table never holds a stale or typed-in result.

Functions: add_record, update_record, delete_record, delete_all, get_record, search_records,
import_file, stats, and the helpers used by the Records page.
"""
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

from . import config, ranking
from .database import _connect
from .model_service import ValidationError

OUTCOMES = ["unknown", "yes", "no"]      # did the customer really subscribe? (unknown = not known yet)
NAME_MAX = 60
NOTES_MAX = 300
FIELD_NAMES = [f["name"] for f in config.FIELDS]
TEXT_FIELDS = {"job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"}

# The only sort orders the page can ask for (a fixed list keeps the SQL safe).
SORTS = {
    "Newest first": "id DESC",
    "Oldest first": "id ASC",
    "Highest score": "score DESC, id DESC",
    "Lowest score": "score ASC, id DESC",
    "Name A-Z": "name COLLATE NOCASE ASC",
    "Age (young first)": "age ASC, id DESC",
}


def _q(name):
    """Quote a column name ('default' is a reserved word in SQL)."""
    return '"' + name + '"'


def _create_table(conn):
    columns = ", ".join(f"{_q(n)} {'TEXT' if n in TEXT_FIELDS else 'INTEGER'} NOT NULL" for n in FIELD_NAMES)
    conn.execute(f"""CREATE TABLE IF NOT EXISTS customers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        notes TEXT NOT NULL DEFAULT '',
        outcome TEXT NOT NULL DEFAULT 'unknown',
        {columns},
        score REAL NOT NULL,
        decision TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'manual',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL)""")
    # a database made by an older version has no 'outcome' column yet: add it, keep the old records
    existing = [row[1] for row in conn.execute("PRAGMA table_info(customers)")]
    if "outcome" not in existing:
        conn.execute("ALTER TABLE customers ADD COLUMN outcome TEXT NOT NULL DEFAULT 'unknown'")


@contextmanager
def _Session():
    """with _Session() as conn: ...   opens the database, makes sure the table exists,
    saves the changes at the end and closes the file."""
    with _connect() as conn:
        _create_table(conn)
        yield conn


# ---------------------------------------------------------------- checking the input
def check_name_and_notes(name, notes):
    """Returns (clean_name, clean_notes, list_of_errors)."""
    errors = []
    name = (name or "").strip()
    notes = (notes or "").strip()
    if not name:
        errors.append("Customer name: this field is required.")
    elif len(name) > NAME_MAX:
        errors.append(f"Customer name: at most {NAME_MAX} characters.")
    if len(notes) > NOTES_MAX:
        errors.append(f"Notes: at most {NOTES_MAX} characters.")
    return name, notes, errors


def _clean_outcome(outcome):
    """Returns (outcome, error_or_None). Empty means unknown."""
    text = str(outcome or "unknown").strip().lower() or "unknown"
    if text not in OUTCOMES:
        return "unknown", "Actual outcome: choose unknown, yes or no."
    return text, None


def _prepare(service, name, notes, details, outcome="unknown"):
    """Validate everything, score the customer. Returns (name, notes, clean, result, outcome)."""
    name, notes, errors = check_name_and_notes(name, notes)
    outcome, outcome_error = _clean_outcome(outcome)
    if outcome_error:
        errors.append(outcome_error)
    clean, result = None, None
    try:
        clean = service.validate_customer(details)
        result = service.score_customer(clean)
    except ValidationError as err:
        errors.extend(err.details)
    if errors:
        raise ValidationError("Some details are missing or wrong. Nothing was saved.", errors)
    return name, notes, clean, result, outcome


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _row_to_dict(row):
    record = {k: row[k] for k in row.keys()}
    return record


# ---------------------------------------------------------------- create / read / update / delete
def add_record(service, name, notes, details, source="manual", outcome="unknown"):
    """Validate, score and save a new customer. Returns the saved record."""
    name, notes, clean, result, outcome = _prepare(service, name, notes, details, outcome)
    now = _now()
    cols = ["name", "notes", "outcome"] + FIELD_NAMES + ["score", "decision", "source", "created_at", "updated_at"]
    values = ([name, notes, outcome] + [clean[n] for n in FIELD_NAMES]
              + [result["score"], result["decision"], source, now, now])
    sql = f"INSERT INTO customers ({', '.join(_q(c) for c in cols)}) VALUES ({', '.join('?' * len(cols))})"
    with _Session() as conn:
        new_id = conn.execute(sql, values).lastrowid
    return get_record(new_id)


def get_record(record_id):
    with _Session() as conn:
        row = conn.execute("SELECT * FROM customers WHERE id = ?", (int(record_id),)).fetchone()
    return _row_to_dict(row) if row else None


def update_record(service, record_id, name, notes, details, outcome="unknown"):
    """Validate, score again and save the changes of an existing customer."""
    if get_record(record_id) is None:
        raise ValidationError("This record no longer exists. It may have been deleted.")
    name, notes, clean, result, outcome = _prepare(service, name, notes, details, outcome)
    assignments = ["name", "notes", "outcome"] + FIELD_NAMES + ["score", "decision", "updated_at"]
    values = ([name, notes, outcome] + [clean[n] for n in FIELD_NAMES]
              + [result["score"], result["decision"], _now()])
    sql = f"UPDATE customers SET {', '.join(_q(c) + ' = ?' for c in assignments)} WHERE id = ?"
    with _Session() as conn:
        conn.execute(sql, values + [int(record_id)])
    return get_record(record_id)


def delete_record(record_id):
    """Delete one record. Returns True if something was deleted."""
    with _Session() as conn:
        return conn.execute("DELETE FROM customers WHERE id = ?", (int(record_id),)).rowcount > 0


def delete_all():
    with _Session() as conn:
        return conn.execute("DELETE FROM customers").rowcount


def count():
    with _Session() as conn:
        return conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]


# ---------------------------------------------------------------- search and filter
def search_records(text="", decisions=None, jobs=None, months=None, age_range=None,
                   score_range=None, sort="Newest first", limit=None, outcomes=None):
    """Return the records that match ALL the filters that are given.

    text         part of the name, notes, job, or the record number
    decisions    list like ["CALL"]; jobs/months/outcomes: lists of allowed values
    age_range    (low, high); score_range (low, high)
    """
    where, params = [], []
    text = (text or "").strip()
    if text:
        like = f"%{text}%"
        clause = "(name LIKE ? OR notes LIKE ? OR job LIKE ?"
        params += [like, like, like]
        if text.isdigit():
            clause += " OR id = ?"
            params.append(int(text))
        where.append(clause + ")")
    for column, chosen in (("decision", decisions), ("job", jobs), ("month", months), ("outcome", outcomes)):
        if chosen:
            where.append(f"{_q(column)} IN ({', '.join('?' * len(chosen))})")
            params += list(chosen)
    if age_range:
        where.append("age BETWEEN ? AND ?")
        params += [age_range[0], age_range[1]]
    if score_range:
        where.append("score BETWEEN ? AND ?")
        params += [score_range[0], score_range[1]]
    order = SORTS.get(sort, SORTS["Newest first"])
    sql = "SELECT * FROM customers"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY " + order
    if limit:
        sql += " LIMIT " + str(int(limit))
    with _Session() as conn:
        return [_row_to_dict(r) for r in conn.execute(sql, params).fetchall()]


def distinct_values(column):
    """Values that exist in the table for a column (used to fill the filter boxes)."""
    if column not in FIELD_NAMES:
        raise ValueError("Unknown column")
    with _Session() as conn:
        rows = conn.execute(f"SELECT DISTINCT {_q(column)} FROM customers ORDER BY 1").fetchall()
    return [r[0] for r in rows]


def age_bounds():
    with _Session() as conn:
        row = conn.execute("SELECT MIN(age), MAX(age) FROM customers").fetchone()
    return (row[0], row[1]) if row[0] is not None else (18, 100)


# ---------------------------------------------------------------- import a CSV file
def import_file(frame, service):
    """Validate every row, score it and save all of them. All or nothing.

    The CSV needs the 15 customer columns. Optional columns: name, notes, and the real outcome
    in a column called y (like bank.csv) or outcome (yes / no / unknown). Other columns, such as
    duration, are ignored.
    """
    ranked = ranking.rank_customers(frame, service)["frame"].sort_values("customer_no")
    names = notes = outcomes = None
    if "name" in frame.columns:
        names = frame["name"].fillna("").astype(str).str.strip().tolist()
    if "notes" in frame.columns:
        notes = frame["notes"].fillna("").astype(str).str.strip().tolist()
    outcome_column = next((c for c in ("outcome", "y") if c in frame.columns), None)
    if outcome_column:
        outcomes = frame[outcome_column].fillna("").astype(str).str.strip().str.lower().tolist()
    problems, rows = [], []
    now = _now()
    for position, (_, row) in enumerate(ranked.iterrows()):
        name = (names[position] if names else "") or f"Imported customer {position + 1}"
        note = notes[position] if notes else ""
        name, note, errors = check_name_and_notes(name, note)
        outcome = "unknown"
        if outcomes:
            outcome, outcome_error = _clean_outcome(outcomes[position])
            if outcome_error:
                errors.append(f"Column '{outcome_column}' must be yes, no or unknown.")
        if errors:
            problems.append(f"File line {position + 2}: " + " ".join(errors))
            continue
        rows.append([name, note, outcome]
                    + [row[n].item() if hasattr(row[n], "item") else row[n] for n in FIELD_NAMES]
                    + [float(row["score"]), row["decision"], "csv import", now, now])
    if problems:
        raise ValidationError("The file has problems. Nothing was saved.", problems[:10])
    cols = ["name", "notes", "outcome"] + FIELD_NAMES + ["score", "decision", "source", "created_at", "updated_at"]
    sql = f"INSERT INTO customers ({', '.join(_q(c) for c in cols)}) VALUES ({', '.join('?' * len(cols))})"
    with _Session() as conn:
        conn.executemany(sql, rows)
    return len(rows)


# ---------------------------------------------------------------- numbers for the dashboard
def stats():
    """Real counts from the table, for the Home page and the Records page."""
    with _Session() as conn:
        row = conn.execute("SELECT COUNT(*), COALESCE(SUM(decision='CALL'),0), COALESCE(AVG(score),0), "
                           "MAX(updated_at) FROM customers").fetchone()
        total, calls = row[0], int(row[1])
        known = conn.execute("SELECT COUNT(*), COALESCE(SUM(outcome='yes'),0) FROM customers "
                             "WHERE outcome IN ('yes','no')").fetchone()
        by_job = conn.execute("SELECT job, COUNT(*) AS n, SUM(decision='CALL') AS calls FROM customers "
                              "GROUP BY job ORDER BY n DESC, job").fetchall()
        bands = conn.execute("SELECT CASE WHEN score < 0.2 THEN '0-0.2' WHEN score < 0.4 THEN '0.2-0.4' "
                             "WHEN score < 0.6 THEN '0.4-0.6' WHEN score < 0.8 THEN '0.6-0.8' ELSE '0.8-1.0' END, "
                             "COUNT(*) FROM customers GROUP BY 1").fetchall()
    band_counts = {label: 0 for label in ("0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0")}
    band_counts.update({label: n for label, n in bands})
    return {"total": total, "call": calls, "skip": total - calls,
            "average_score": round(row[2], 3), "last_change": row[3],
            "known_outcome": known[0], "subscribed": int(known[1]),
            "by_job": [{"job": r[0], "customers": r[1], "call": int(r[2])} for r in by_job],
            "score_bands": band_counts}


def to_form_values(record):
    """A saved record as the dict the form fields expect."""
    return {n: record[n] for n in FIELD_NAMES}


def labeled_frame():
    """Customers whose real outcome is known, as a table like bank.csv: the 15 details and y (yes/no).

    Home, Insights and Model results use this table when it is big enough (core/datasource.py).
    """
    columns = ", ".join(_q(n) for n in FIELD_NAMES)
    with _Session() as conn:
        rows = conn.execute(f"SELECT {columns}, outcome AS y FROM customers "
                            "WHERE outcome IN ('yes', 'no') ORDER BY id").fetchall()
    return pd.DataFrame([dict(zip(FIELD_NAMES + ["y"], tuple(r))) for r in rows], columns=FIELD_NAMES + ["y"])
