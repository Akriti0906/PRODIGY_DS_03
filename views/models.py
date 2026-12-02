"""Model results: comparison, confusion matrix, tree, and the business value."""
import pandas as pd
import streamlit as st

import ui
from core import config, metrics


def render():
    ui.header("Model results", "How the models were compared and what the final Decision Tree achieves.")
    tab1, tab2, tab3, tab4 = st.tabs(["Model comparison", "Final tree results", "Decision tree", "Business value"])
    with tab1:
        _comparison()
    with tab2:
        _final_tree()
    with tab3:
        _tree_picture()
    with tab4:
        _business_value()


def _comparison():
    table = ui.model_table()
    if table.empty:
        st.warning("outputs/model_comparison.csv was not found. Run train_model.py first.")
        return
    ui.show(ui.table(table, decimals={"Accuracy": 3, "Precision": 3, "Recall": 3, "F1": 3}, max_height=300))
    st.write("")
    ui.show(ui.grouped_bars(table, "Model", ["Precision", "Recall", "F1"], [ui.AMBER, ui.GREEN, ui.SOFT], top=0.5))
    st.markdown("""
- **Accuracy** counts all correct answers. 'Always predict no' scores 0.885 but finds no subscriber at all.
- **Precision**: of the customers called, how many really subscribed.
- **Recall**: of all customers who would subscribe, how many were found.
- **F1** balances precision and recall.
- The **pruned tree** finds the most subscribers (recall 0.442). The Random Forest has a slightly higher F1, but the
  tree was kept as the final model because its rules can be read and explained.
""")
    st.caption("Table read from outputs/model_comparison.csv, written by train_model.py.")


def _final_tree():
    source = ui.get_source()
    ev = source.evaluation
    c = ev["confusion"]
    ui.source_note(source)
    if source.using_database:
        st.info("These numbers use the customers in your database. If you imported bank.csv, the model has "
                "already seen many of them while training, so the results look better than they would for "
                "new customers. The original 905 test customers give the fair result.")
    cols = st.columns(4)
    values = [("Accuracy", f"{ev['accuracy']:.3f}", ""), ("Precision", f"{ev['precision']:.3f}", "flagged who subscribe"),
              ("Recall", f"{ev['recall']:.3f}", "subscribers found"), ("F1 score", f"{ev['f1']:.3f}", "")]
    for col, (label, value, note) in zip(cols, values):
        with col:
            ui.card(label, value, note)
    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        ui.show(ui.confusion_html(c["tn"], c["fp"], c["fn"], c["tp"]))
        st.caption(f"{'Customers with a known outcome' if source.using_database else 'Test customers'}: "
                   f"{ev['test_rows']:,}. Of them, {ev['test_subscribers']:,} really subscribed.")
    with right:
        st.subheader("What the tree relied on")
        imp = ui.importance().head(8)
        ui.show(ui.bar_h(imp, "feature", "importance", "Importance", height=290))
    st.success(f"The tree flags {ev['flagged']:,} of {ev['test_rows']:,} customers ({ev['flagged_share'] * 100:.1f}%). "
               f"Of those, {c['tp']} subscribed, so {ev['fewer_calls_share'] * 100:.1f}% of the calls are saved. "
               f"Tree depth {ev['tree_depth']}, {ev['tree_leaves']} leaves.")


def _tree_picture():
    path = config.OUTPUTS_DIR / "decision_tree.png"
    if path.exists():
        st.image(str(path), caption="The final tree, top 3 levels (from outputs/decision_tree.png). "
                                    "Each box asks one question about the customer.", width="stretch")
    else:
        st.warning("outputs/decision_tree.png was not found. Run train_model.py first.")
    st.write("The first question is about the **contact type**, and the second about the **month**. "
             "Orange boxes mostly say 'no', blue boxes mostly say 'yes'.")


def _business_value():
    source = ui.get_source()
    ui.source_note(source)
    st.write("The euro values below are **assumptions** you can change. The calls and subscribers are real "
             + ("results on your database." if source.using_database else "test results."))
    c1, c2 = st.columns(2)
    call_cost = c1.slider("Cost of one call (euros)", 0.0, 30.0, float(config.COST_PER_CALL), 0.5)
    profit = c2.slider("Profit from one deposit (euros)", 10.0, 200.0, float(config.PROFIT_PER_DEPOSIT), 5.0)
    result = source.cost_benefit(call_cost, profit)
    table = pd.DataFrame(result["strategies"])
    shown = table.rename(columns={"strategy": "Strategy", "calls": "Calls", "subscribers": "Subscribers", "profit": "Profit (euros)"})
    left, right = st.columns([3, 2])
    with left:
        ui.show(ui.table(shown, decimals={"Profit (euros)": 0}, max_height=240))
        ui.show(ui.bar_h(shown, "Strategy", "Profit (euros)", "Profit (euros)", sort=None, height=170))
    with right:
        ui.card("Break-even call cost",
                f"{result['break_even_call_cost']:.2f} euros" if result["break_even_call_cost"] is not None else "-",
                "above this, calling only flagged customers earns more than calling everyone")
    flagged = table.iloc[2]["profit"]
    everyone = table.iloc[1]["profit"]
    if flagged >= everyone:
        st.success(f"Calling only flagged customers earns {flagged - everyone:,.0f} euros more than calling everyone.")
    else:
        st.warning(f"With these values, calling everyone earns {everyone - flagged:,.0f} euros more. "
                   "The saving from fewer calls is too small.")
