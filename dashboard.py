"""Lead Scoring Dashboard (Streamlit).

Run:   streamlit run dashboard.py
"""
import streamlit as st

import ui
from views import home, insights, models, rank, records, score

st.set_page_config(page_title="Lead Scoring Dashboard", page_icon="📊", layout="wide")
ui.setup_page()

pages = [
    st.Page(home.render, title="Home", icon=":material/home:", url_path="home", default=True),
    st.Page(score.render, title="Score a customer", icon=":material/person_search:", url_path="score"),
    st.Page(records.render, title="Customer records", icon=":material/database:", url_path="records"),
    st.Page(rank.render, title="Rank a file", icon=":material/format_list_numbered:", url_path="rank"),
    st.Page(insights.render, title="Insights", icon=":material/insights:", url_path="insights"),
    st.Page(models.render, title="Model results", icon=":material/account_tree:", url_path="models"),
]
navigation = st.navigation(pages)

service = ui.get_model_service()
with st.sidebar:
    st.markdown("**Lead Scoring Dashboard**")
    st.caption("Decision Tree, depth %d, %d leaves" % (service.model.get_depth(), service.model.get_n_leaves()))
    st.caption("Model: " + service.status["source"])
    st.checkbox("Use my database for Home, Insights and Model results", value=True, key="use_database",
                help="When your database has 100 or more customers with a known outcome (yes or no), "
                     "these pages show numbers from your database. Untick to see the original bank.csv.")
    st.caption("Akriti Baluni | Prodigy InfoTech, Data Science (DS_03)")

navigation.run()
