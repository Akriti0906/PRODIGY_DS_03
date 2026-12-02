"""Upload a file of customers and get them ranked from most to least likely."""
import io

import pandas as pd
import streamlit as st

import ui
from core import config, ranking, records
from core.model_service import ValidationError

SAMPLE = config.BASE_DIR / "sample_customers.csv"


def render():
    ui.header("Rank a file of customers",
              "Upload a CSV with the 15 customer columns. The best leads come first.")
    service = ui.get_model_service()

    upload = st.file_uploader("Customer file (CSV, separated by ; or ,)", type=["csv"])
    use_sample = st.checkbox("Use the sample file instead (30 customers)", value=upload is None)
    if SAMPLE.exists():
        st.download_button("Download the sample file (also a template)", SAMPLE.read_bytes(),
                           file_name="sample_customers.csv", mime="text/csv")

    if upload is not None and not use_sample:
        raw = upload.getvalue()
    elif use_sample and SAMPLE.exists():
        raw = SAMPLE.read_bytes()
    else:
        st.info("Choose a file to begin.")
        return

    try:
        outcome = ranking.rank_customers(ranking.read_customer_file(raw), service)
    except ValidationError as err:
        st.error(err.message)
        for line in err.details:
            st.write(f"- {line}")
        st.caption("Required columns: " + ", ".join(service.features))
        return

    summary, frame = outcome["summary"], outcome["frame"]
    source_frame = ranking.read_customer_file(raw)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.card("Customers scored", summary["total"])
    with c2:
        ui.card("Marked CALL", summary["call"], f"{summary['call_share'] * 100:.1f}% of the file")
    with c3:
        ui.card("Marked SKIP", summary["skip"])
    with c4:
        ui.card("Highest score", f"{frame['score'].max():.3f}")

    st.write("")
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Ranked customers")
        lead_columns = ["customer_no", "score", "decision"]
        shown = frame[lead_columns + [c for c in frame.columns if c not in lead_columns]]
        ui.show(ui.table(shown, decimals={"score": 3}, bars={"score": (0.0, 1.0)}, max_rows=500, max_height=430))
    with right:
        st.subheader("Score bands")
        bands = pd.DataFrame({"Band": list(summary["score_bands"]), "Customers": list(summary["score_bands"].values())})
        ui.show(ui.bar_h(bands, "Band", "Customers", "Customers", sort=list(summary["score_bands"]), height=230))
        st.caption(summary["tied_scores_note"])

    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, sep=";")
    st.download_button("Download ranked_customers.csv", buffer.getvalue(),
                       file_name="ranked_customers.csv", mime="text/csv", type="primary")

    st.write("")
    if st.button(f"Save these {len(frame):,} customers to Customer records"):
        try:
            added = records.import_file(source_frame, service)
        except ValidationError as err:
            st.error(err.message)
            for line in err.details:
                st.write(f"- {line}")
        else:
            st.success(f"Saved {added:,} customers. Open the Customer records page to see them.")
