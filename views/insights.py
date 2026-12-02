"""How the subscription rate differs between groups of customers (real data)."""
import pandas as pd
import streamlit as st

import ui

CHOICES = {"Job": "job", "Month of last contact": "month", "Previous campaign outcome": "poutcome",
           "Contact type": "contact", "Age group": "age_group", "Marital status": "marital",
           "Education": "education", "Housing loan": "housing", "Personal loan": "loan"}
NATURAL_ORDER = {"age_group": ["29 or younger", "30-44", "45-59", "60 and over"]}
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def render():
    source = ui.get_source()
    ui.header("Insights from the data", "Which customers said yes more often? Real figures from the data below.")
    ui.source_note(source)
    data = source.summary
    overall = data["subscribe_rate"]

    label = st.selectbox("Compare customers by", list(CHOICES))
    column = CHOICES[label]
    table = pd.DataFrame(data["rates"][column])
    sort = "-x"
    if column == "month":
        sort = MONTHS
    elif column in NATURAL_ORDER:
        sort = NATURAL_ORDER[column]

    chart_data = table.rename(columns={"group": label, "rate": "Subscribed (%)", "customers": "Customers"})
    small = table[table["customers"] < 100]
    ui.show(ui.bar_h(chart_data, label, "Subscribed (%)", "Customers who subscribed (%)", sort=sort, rule=overall,
                     faint=list(small["group"])))
    st.caption(f"The dashed line is the overall rate ({overall}%). Light bars have fewer than 100 customers.")

    if not small.empty:
        names = ", ".join(small["group"])
        st.warning(f"Be careful: these groups have fewer than 100 customers, so their rates are less reliable: {names}.")
    ui.show(ui.table(chart_data.rename(columns={"subscribed": "Subscribed"}), decimals={"Subscribed (%)": 1}, max_height=360))
    st.caption("These are patterns in this sample. They do not prove that one thing causes another.")

    st.divider()
    st.subheader("Why the call length is not used")
    med = data["median_duration_seconds"]
    if not med:
        st.write("The call length is not stored in your database, because it is only known **after** the call. "
                 "The model leaves it out and uses only what is known before calling.")
        return
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        ui.card("Subscribed", f"{med['yes']:.0f} s", "median length of last call")
    with c2:
        ui.card("Did not subscribe", f"{med['no']:.0f} s", "median length of last call")
    with c3:
        st.write("Customers who subscribed had much longer calls. But the length is only known **after** the call, "
                 "so using it would be data leakage. The model leaves it out and uses only what is known before calling.")
