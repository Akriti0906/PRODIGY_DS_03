"""Home page: what the project is, and the main real numbers."""
import pandas as pd
import streamlit as st

import ui
from views import records as records_page
from core import metrics, records


def render():
    ui.header("Bank Term-Deposit Lead Scoring",
              "Who should the bank call first? A Decision Tree gives every customer a score.")
    source = ui.get_source()
    data, ev = source.summary, source.evaluation
    ui.source_note(source)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.card("Customers studied", f"{data['rows']:,}",
                "your database" if source.using_database else "bank.csv, Portuguese bank")
    with c2:
        ui.card("Said yes", f"{data['subscribe_rate']}%", f"{data['subscribed']} of {data['rows']:,} customers")
    with c3:
        ui.card("Flagged who subscribe", f"{ev['precision'] * 100:.1f}%", f"{ev['precision'] * 100 / data['subscribe_rate']:.1f}x random calling" if data["subscribe_rate"] else "")
    with c4:
        ui.card("Fewer calls", f"{ev['fewer_calls_share'] * 100:.1f}%", f"{ev['flagged']} calls instead of {ev['test_rows']:,}")

    st.write("")
    st.subheader("The problem")
    st.write(
        f"A bank phones customers to sell a term deposit, but only **{data['subscribe_rate']}%** say yes. "
        "Most calls are wasted. This tool scores each customer so the team can **call the likely ones first**. "
        "A Decision Tree is used because its rules can be read and explained."
    )

    st.subheader("How it works")
    if source.using_database:
        test_text = (f"The model scores your {data['rows']:,} customers with a known outcome and the answers are "
                     "compared with what really happened.")
    else:
        test_text = f"It is tested on the other {ev['test_rows']} customers it has never seen."
    steps = [("1. Data", f"{data['rows']:,} customers and 15 details each (the call length is left out because it is only known after the call)."),
             ("2. Train", "A Decision Tree of depth 5 learns from 80% of the customers, with balanced class weights."),
             ("3. Test", test_text),
             ("4. Score", "Every customer gets a score from 0 to 1 and a CALL or SKIP decision.")]
    for col, (title, text) in zip(st.columns(4), steps):
        with col:
            st.markdown(f"<div class='step'><b>{title}</b><br>{text}</div>", unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Most customers say no")
        balance = pd.DataFrame({"Answer": ["No", "Yes"], "Customers": [data["not_subscribed"], data["subscribed"]]})
        ui.show(ui.bar_h(balance, "Answer", "Customers", "Number of customers", sort=["No", "Yes"], height=150))
        st.caption("This imbalance is why accuracy alone can mislead: saying 'no' to everyone is "
                   f"{data['always_no_accuracy']}% accurate but finds nobody.")
    with right:
        st.subheader("Calls needed")
        strategies = pd.DataFrame(source.cost_benefit()["strategies"])
        strategies = strategies[strategies["calls"] > 0].copy()
        strategies["strategy"] = strategies["strategy"].replace({"Call only customers the model flags": "Call flagged only"})
        ui.show(ui.bar_h(strategies, "strategy", "calls", "Calls on your customers" if source.using_database else "Calls on the test customers", color=ui.AMBER, sort="-x", height=150))
        st.caption("Calling only the flagged customers needs far fewer calls.")

    st.subheader("Your customer database")
    stats = records.stats()
    if stats["total"] == 0:
        st.write("No customers saved yet. Open **Customer records** to add your own customers, "
                 "or import a CSV file. The numbers and charts here then come from your database.")
    else:
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            ui.card("Records saved", f"{stats['total']:,}", "in your database")
        with d2:
            ui.card("Marked CALL", f"{stats['call']:,}", f"{stats['call'] / stats['total'] * 100:.1f}% of records")
        with d3:
            ui.card("Marked SKIP", f"{stats['skip']:,}")
        with d4:
            ui.card("Average score", f"{stats['average_score']:.3f}")
        st.write("")
        records_page.database_charts(stats)

    st.info("Use the menu on the left: **Customer records**, **Score a customer**, **Rank a file**, "
            "**Insights** and **Model results**.")

