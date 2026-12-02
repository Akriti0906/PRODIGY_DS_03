"""Score one customer and see why the model decided so."""
import pandas as pd
import streamlit as st

import ui
from core import database, records
from core.model_service import ValidationError

EXAMPLES = {
    "Customer A (earlier campaign succeeded)": dict(age=35, job="management", month="mar", poutcome="success",
                                                    pdays=90, previous=2, balance=2500),
    "Customer B (new, has loans, small balance)": dict(age=29, job="blue-collar", housing="yes", loan="yes",
                                                       balance=50, campaign=4),
    "Customer C (retired, no loans, good balance)": dict(age=66, job="retired", housing="no", loan="no",
                                                         balance=3000, month="oct"),
}


def _key(name):
    return f"field_{name}"


def _fill(values, fields):
    """Put default values, then the example values, into the form."""
    for field in fields:
        st.session_state[_key(field["name"])] = values.get(field["name"], field["default"])


def render():
    ui.header("Score a customer", "Enter the details, or load an example, and the model says CALL or SKIP.")
    service = ui.get_model_service()
    fields = service.fields

    for field in fields:                                   # first visit: start with defaults
        st.session_state.setdefault(_key(field["name"]), field["default"])

    st.write("**Quick examples**")
    cols = st.columns(len(EXAMPLES) + 1)
    for col, (label, values) in zip(cols, EXAMPLES.items()):
        col.button(label, on_click=_fill, args=(values, fields), width="stretch")
    cols[-1].button("Reset to defaults", on_click=_fill, args=({}, fields), width="stretch")

    with st.form("score_form"):
        columns = st.columns(3)
        for i, field in enumerate(fields):
            box = columns[i % 3]
            if field["kind"] == "choice":
                box.selectbox(field["label"], field["options"], key=_key(field["name"]), help=field["help"])
            else:
                box.number_input(field["label"], min_value=field["min"], max_value=field["max"], step=1,
                                 key=_key(field["name"]), help=f"{field['help']} ({field['min']} to {field['max']})")
        submitted = st.form_submit_button("Score this customer", type="primary")

    if submitted:
        details = {f["name"]: st.session_state[_key(f["name"])] for f in fields}
        try:
            clean = service.validate_customer(details)
            result = service.score_customer(clean)
            database.add_score(clean, result["score"], result["decision"])
            st.session_state["last_result"] = result
            st.session_state["last_clean"] = clean
        except ValidationError as err:
            st.session_state.pop("last_result", None)
            st.session_state.pop("last_clean", None)
            st.error(err.message)
            for line in err.details:
                st.write(f"- {line}")

    result = st.session_state.get("last_result")
    if result:
        _show_result(result)
        _save_box(service)
    _show_history()


def _show_result(result):
    call = result["decision"] == "CALL"
    css = "result-call" if call else "result-skip"
    headline = "CALL: worth calling" if call else "SKIP: not a priority"
    st.markdown(f"<div class='{css}'><div class='result-big'>{headline}</div>"
                f"<div>Model score for 'yes': <b>{result['score']:.3f}</b></div></div>", unsafe_allow_html=True)
    st.progress(min(max(result["score"], 0.0), 1.0))
    st.write("**Why? The path this customer took through the tree:**")
    for step in result["reasons"]:
        st.write(f"- {step}")
    st.caption("The score is the share of similar training customers who said yes. It is a rough guide from "
               "a small dataset, not a guarantee.")


def _save_box(service):
    """Keep the scored customer in the Customer records database."""
    st.write("**Keep this customer?**")
    with st.form("save_form"):
        name = st.text_input("Customer name *", placeholder="For example: Ravi Sharma")
        save = st.form_submit_button("Save to Customer records")
    if save:
        try:
            saved = records.add_record(service, name, "", st.session_state["last_clean"], source="score page")
        except ValidationError as err:
            st.error(err.message)
            for line in err.details:
                st.write(f"- {line}")
        else:
            st.success(f"Saved as record #{saved['id']}. Find it on the Customer records page.")


def _show_history():
    st.divider()
    st.subheader("Recently scored customers")
    rows = database.list_scores(10)
    if not rows:
        st.write("Nothing scored yet.")
        return
    table = pd.DataFrame([{"Time": r["created_at"].replace("T", " "), "Age": r["inputs"]["age"],
                           "Job": r["inputs"]["job"], "Month": r["inputs"]["month"],
                           "Previous outcome": r["inputs"]["poutcome"], "Score": r["score"],
                           "Decision": r["decision"]} for r in rows])
    ui.show(ui.table(table, decimals={"Score": 3}, max_height=360))
    stats = database.stats()
    st.caption(f"{stats['total']} customers scored in total ({stats['call']} CALL, {stats['skip']} SKIP).")
    if st.button("Clear history"):
        database.clear()
        st.rerun()
