"""Customer records: your own customer database. Add, view, search, edit, delete and import.

Everything on this page reads from and writes to the SQLite table `customers`
(see core/records.py). The model scores each customer when it is saved.
"""
import io

import pandas as pd
import streamlit as st

import ui
from core import config, datasource, ranking, records
from core.model_service import ValidationError

SAMPLE = config.BASE_DIR / "sample_customers.csv"
SHOW_COLUMNS = [("id", "ID"), ("name", "Name"), ("age", "Age"), ("job", "Job"), ("balance", "Balance"),
                ("month", "Month"), ("poutcome", "Previous outcome"), ("score", "Score"),
                ("decision", "Decision"), ("outcome", "Actual outcome"), ("source", "Source"), ("updated_at", "Last changed")]


# ---------------------------------------------------------------- small helpers
def _flash(kind, text):
    """Keep a message over the next page refresh, so it shows after the table is updated."""
    st.session_state["flash"] = (kind, text)


def _show_flash():
    item = st.session_state.pop("flash", None)
    if item:
        (st.success if item[0] == "success" else st.warning)(item[1])


def _show_errors(err):
    st.error(err.message)
    for line in err.details:
        st.write(f"- {line}")


def _table_frame(rows):
    frame = pd.DataFrame(rows)[[c for c, _ in SHOW_COLUMNS]]
    frame["updated_at"] = frame["updated_at"].str.replace("T", " ")
    return frame.rename(columns=dict(SHOW_COLUMNS))


def _customer_fields(service, prefix, record=None):
    """Draw the name, the 15 detail fields, the real outcome and notes. Returns (name, notes, details, outcome)."""
    name = st.text_input("Customer name *", value=record["name"] if record else "", key=f"{prefix}_name",
                         placeholder="For example: Ravi Sharma", help="Required. Any name or reference.")
    columns = st.columns(3)
    details = {}
    for i, field in enumerate(service.fields):
        box, key = columns[i % 3], f"{prefix}_{field['name']}"
        current = record[field["name"]] if record else field["default"]
        if field["kind"] == "choice":
            details[field["name"]] = box.selectbox(field["label"], field["options"], key=key, help=field["help"],
                                                   index=field["options"].index(current))
        else:
            details[field["name"]] = box.number_input(field["label"], min_value=field["min"], max_value=field["max"],
                                                      value=int(current), step=1, key=key,
                                                      help=f"{field['help']} ({field['min']} to {field['max']})")
    outcome = st.selectbox("Did this customer really subscribe? (optional)", records.OUTCOMES,
                           index=records.OUTCOMES.index(record["outcome"]) if record else 0, key=f"{prefix}_outcome",
                           help="Choose yes or no only if you know what really happened. Customers with a known "
                                "outcome are used by Home, Insights and Model results. Leave 'unknown' otherwise.")
    notes = st.text_area("Notes (optional)", value=record["notes"] if record else "", key=f"{prefix}_notes",
                         height=80)
    return name, notes, details, outcome


# ---------------------------------------------------------------- the page
def render():
    ui.header("Customer records", "Your own customer database: add, search, edit and delete customers.")
    service = ui.get_model_service()
    _show_flash()
    _top_cards()

    tabs = st.tabs(["All records", "Add customer", "Edit or delete", "Import CSV", "Statistics"])
    with tabs[0]:
        _all_records()
    with tabs[1]:
        _add_customer(service)
    with tabs[2]:
        _edit_or_delete(service)
    with tabs[3]:
        _import_csv(service)
    with tabs[4]:
        database_charts(records.stats())


def _top_cards():
    s = records.stats()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.card("Records saved", f"{s['total']:,}", "in the database")
    with c2:
        ui.card("Marked CALL", f"{s['call']:,}", f"{s['call'] / s['total'] * 100:.1f}% of records" if s["total"] else "")
    with c3:
        ui.card("Marked SKIP", f"{s['skip']:,}")
    with c4:
        ui.card("Average score", f"{s['average_score']:.3f}" if s["total"] else "-",
                f"last change {s['last_change'].replace('T', ' ')}" if s["total"] else "no records yet")
    known, needed = s["known_outcome"], datasource.MIN_KNOWN
    if known >= needed:
        st.success(f"{known:,} customers have a known outcome, so Home, Insights and Model results "
                   "are showing numbers from your database.")
    else:
        st.caption(f"{known:,} customers have a known outcome (yes or no). With {needed} or more, Home, Insights "
                   "and Model results use your database instead of bank.csv.")
    st.write("")


# ---------------------------------------------------------------- tab 1: view, search, filter
def _all_records():
    if records.count() == 0:
        st.info("No customers saved yet. Use **Add customer** to enter one, or **Import CSV** to add a file.")
        return

    first = st.columns([2, 1.3, 1.3])
    text = first[0].text_input("Search", key="f_text", placeholder="name, note, job or record number")
    decisions = first[1].multiselect("Decision", ["CALL", "SKIP"], key="f_decision")
    jobs = first[2].multiselect("Job", records.distinct_values("job"), key="f_job")
    second = st.columns([1.3, 1.3, 1, 1])
    months = second[0].multiselect("Month", records.distinct_values("month"), key="f_month")
    age_low, age_high = second[1].slider("Age", 18, 100, (18, 100), key="f_age")
    score_low, score_high = second[2].slider("Score", 0.0, 1.0, (0.0, 1.0), step=0.05, key="f_score")
    sort = second[3].selectbox("Sort by", list(records.SORTS), key="f_sort")

    third = st.columns([1, 1])
    outcomes = third[0].multiselect("Actual outcome", records.OUTCOMES, key="f_outcome")
    page_size = third[1].selectbox("Rows to show", [25, 50, 100, 500], key="f_rows")

    found = records.search_records(text, decisions, jobs, months, (age_low, age_high),
                                   (score_low, score_high), sort, outcomes=outcomes)
    st.caption(f"{len(found):,} of {records.count():,} records match. "
               f"Showing {min(len(found), page_size):,}.")
    if not found:
        st.warning("No record matches these filters. Clear a filter to see more.")
        return
    ui.show(ui.table(_table_frame(found[:page_size]), decimals={"Score": 3}, bars={"Score": (0.0, 1.0)},
                     max_rows=page_size, max_height=460))
    buffer = io.StringIO()
    pd.DataFrame(found).to_csv(buffer, index=False, sep=";")
    st.download_button("Download these records (CSV)", buffer.getvalue(), file_name="customer_records.csv",
                       mime="text/csv")


# ---------------------------------------------------------------- tab 2: add
def _add_customer(service):
    st.subheader("Add a new customer")
    st.caption("Fields marked * are required. The model scores the customer when you save.")
    version = st.session_state.setdefault("add_version", 0)       # a new number gives a fresh, empty form
    with st.form(f"add_form_{version}"):
        name, notes, details, outcome = _customer_fields(service, f"add{version}")
        submitted = st.form_submit_button("Save customer", type="primary")
    if submitted:
        try:
            saved = records.add_record(service, name, notes, details, outcome=outcome)
        except ValidationError as err:
            _show_errors(err)
            return
        st.session_state["add_version"] = version + 1
        _flash("success", f"Saved '{saved['name']}' as record #{saved['id']}. "
                          f"Decision: {saved['decision']} (score {saved['score']:.3f}).")
        st.rerun()


# ---------------------------------------------------------------- tab 3: edit and delete
def _edit_or_delete(service):
    rows = records.search_records(sort="Newest first")
    if not rows:
        st.info("There is nothing to edit yet. Add a customer first.")
        return
    labels = {r["id"]: f"#{r['id']}  {r['name']}  ({r['age']}, {r['job']})" for r in rows}
    ids = list(labels)
    if st.session_state.get("edit_pick") not in labels:
        st.session_state["edit_pick"] = ids[0]
    chosen = st.selectbox("Choose the record to change (you can type to search)", ids,
                          format_func=labels.get, key="edit_pick")
    record = records.get_record(chosen)

    st.subheader(f"Edit record #{record['id']}")
    st.caption(f"Saved {record['created_at'].replace('T', ' ')}. Last changed {record['updated_at'].replace('T', ' ')}. "
               f"Current result: {record['decision']} (score {record['score']:.3f}).")
    with st.form(f"edit_form_{record['id']}_{record['updated_at']}"):
        name, notes, details, outcome = _customer_fields(service, f"edit{record['id']}_{record['updated_at']}", record)
        saved = st.form_submit_button("Save changes", type="primary")
    if saved:
        try:
            updated = records.update_record(service, record["id"], name, notes, details, outcome)
        except ValidationError as err:
            _show_errors(err)
        else:
            _flash("success", f"Record #{updated['id']} updated. New decision: {updated['decision']} "
                              f"(score {updated['score']:.3f}).")
            st.rerun()

    st.divider()
    st.subheader("Delete this record")
    if st.session_state.get("pending_delete") == record["id"]:
        st.warning(f"Delete record #{record['id']} ({record['name']}) for good? This cannot be undone.")
        yes, no, _ = st.columns([1, 1, 3])
        if yes.button("Yes, delete it", type="primary", key="confirm_delete"):
            records.delete_record(record["id"])
            st.session_state.pop("pending_delete", None)
            st.session_state.pop("edit_pick", None)
            _flash("success", f"Record #{record['id']} ({record['name']}) was deleted.")
            st.rerun()
        if no.button("Cancel", key="cancel_delete"):
            st.session_state.pop("pending_delete", None)
            st.rerun()
    elif st.button("Delete this record", key="ask_delete"):
        st.session_state["pending_delete"] = record["id"]
        st.rerun()

    with st.expander("Delete ALL records"):
        st.write(f"This removes all {len(rows)} saved customers. The model and the dataset are not touched.")
        typed = st.text_input("Type DELETE to confirm", key="delete_all_text")
        if st.button("Delete all records", key="delete_all"):
            if typed.strip() == "DELETE":
                removed = records.delete_all()
                st.session_state.pop("edit_pick", None)
                _flash("success", f"All {removed} records were deleted.")
                st.rerun()
            else:
                st.error("Type the word DELETE (capital letters) to confirm.")


# ---------------------------------------------------------------- tab 4: import
def _import_csv(service):
    st.subheader("Import customers from a CSV file")
    st.write("The file needs the 15 customer columns: " + ", ".join(service.features) + ". "
             "Optional columns: **name**, **notes** and the real answer in a column called **y** (yes or no, like "
             "bank.csv) or **outcome**. Other columns such as duration are ignored. Rows are checked first; "
             "if any row is wrong, nothing is saved.")
    if SAMPLE.exists():
        template = pd.read_csv(SAMPLE, sep=";") if ";" in SAMPLE.read_text(encoding="utf-8-sig")[:300] \
            else pd.read_csv(SAMPLE)
        template.insert(0, "notes", "")
        template.insert(0, "name", [f"Sample customer {i}" for i in range(1, len(template) + 1)])
        buffer = io.StringIO()
        template.to_csv(buffer, index=False)
        st.download_button("Download a template file (CSV)", buffer.getvalue(), file_name="customers_template.csv",
                           mime="text/csv")

    upload = st.file_uploader("Customer file (CSV, separated by ; or ,)", type=["csv"], key="import_file")
    if upload is None:
        st.info("Choose a CSV file to begin.")
        return
    raw = upload.getvalue()
    if len(raw) > config.MAX_UPLOAD_BYTES:
        st.error(f"The file is larger than {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        return
    try:
        frame = ranking.read_customer_file(raw)
        ranking.rank_customers(frame, service)                    # check every row before saving
    except ValidationError as err:
        _show_errors(err)
        return
    st.success(f"The file is valid: {len(frame):,} customers found.")
    if st.button(f"Import {len(frame):,} customers", type="primary", key="do_import"):
        try:
            added = records.import_file(frame, service)
        except ValidationError as err:
            _show_errors(err)
            return
        _flash("success", f"Imported {added:,} customers from '{upload.name}'.")
        st.rerun()


# ---------------------------------------------------------------- charts (also used on Home)
def database_charts(s):
    if not s["total"]:
        st.info("The charts appear when you have saved some customers.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Saved customers by job")
        by_job = pd.DataFrame(s["by_job"]).head(10)
        ui.show(ui.bar_h(by_job, "job", "customers", "Customers", sort="-x"))
        st.caption("Top 10 jobs among your saved customers.")
    with right:
        st.subheader("Score bands")
        bands = pd.DataFrame({"Band": list(s["score_bands"]), "Customers": list(s["score_bands"].values())})
        ui.show(ui.bar_h(bands, "Band", "Customers", "Customers", color=ui.AMBER, sort=list(s["score_bands"])))
        st.caption(f"{s['call']} CALL and {s['skip']} SKIP among {s['total']} saved customers.")
