"""Real numbers for the dashboard: dataset statistics, model results, cost and benefit.

Everything is read from your files (bank.csv, outputs/*.csv) or recomputed
with your own model, using the same 80:20 split as train_model.py.
"""
import pandas as pd

from . import config

_cache = {}


def load_dataset():
    if "df" not in _cache:
        df = pd.read_csv(config.DATA_FILE, sep=";").drop_duplicates()
        _cache["df"] = df
    return _cache["df"]


def _rate_table(df, column):
    grouped = df.groupby(column)["y"].agg(customers="size", subscribed=lambda s: int((s == "yes").sum()))
    grouped["rate"] = (grouped["subscribed"] / grouped["customers"] * 100).round(1)
    grouped = grouped.sort_values("rate", ascending=False)
    return [{"group": str(idx), "customers": int(r.customers), "subscribed": int(r.subscribed),
             "rate": float(r.rate)} for idx, r in grouped.iterrows()]


def dataset_summary(df=None):
    """Counts and subscribe rates. Without `df` it uses bank.csv; with `df` (rows with a y column)
    it uses those rows, for example the customers in your database."""
    if df is None:
        if "summary" not in _cache:
            _cache["summary"] = dataset_summary(load_dataset())
        return _cache["summary"]
    yes = int((df["y"] == "yes").sum())
    age_group = pd.cut(df["age"], [0, 29, 44, 59, 200], labels=["29 or younger", "30-44", "45-59", "60 and over"])
    month_order = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    by_month = sorted(_rate_table(df, "month"), key=lambda r: month_order.index(r["group"]))
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "inputs_used": 15,
        "subscribed": yes,
        "not_subscribed": int(len(df) - yes),
        "subscribe_rate": round(yes / len(df) * 100, 1),
        "always_no_accuracy": round((len(df) - yes) / len(df) * 100, 1),
        "missing_values": int(df.isnull().sum().sum()),
        "median_duration_seconds": ({k: float(v) for k, v in df.groupby("y")["duration"].median().items()}
                                    if "duration" in df.columns else None),
        "rates": {
            "job": _rate_table(df, "job"),
            "poutcome": _rate_table(df, "poutcome"),
            "contact": _rate_table(df, "contact"),
            "marital": _rate_table(df, "marital"),
            "education": _rate_table(df, "education"),
            "housing": _rate_table(df, "housing"),
            "loan": _rate_table(df, "loan"),
            "month": by_month,
            "age_group": _rate_table(df.assign(age_group=age_group.astype(str)), "age_group"),
        },
    }


def model_comparison():
    """The table written by train_model.py (the same numbers as in the report)."""
    path = config.OUTPUTS_DIR / "model_comparison.csv"
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict(orient="records")


def _ratio(top, bottom):
    return top / bottom if bottom else 0.0


def evaluate_frame(service, frame):
    """Confusion matrix and metrics of the model on customers whose real answer (y) is known.

    The numbers are counted directly from the model's answers (no scikit-learn needed).
    """
    data = frame.copy()
    for column, encoder in service.encoders.items():
        data[column] = encoder.transform(data[column])
    pred = service.model.predict(data[service.features])
    actual = data["y"].to_numpy()
    n = len(data)
    tp = int(((pred == 1) & (actual == 1)).sum())
    fp = int(((pred == 1) & (actual == 0)).sum())
    fn = int(((pred == 0) & (actual == 1)).sum())
    tn = int(((pred == 0) & (actual == 0)).sum())
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    return {
        "test_rows": n,
        "test_subscribers": int(actual.sum()),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": round(_ratio(tp + tn, n), 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(_ratio(2 * precision * recall, precision + recall), 3),
        "flagged": int(pred.sum()),
        "flagged_share": round(float(pred.mean()), 3) if n else 0.0,
        "fewer_calls_share": round(1 - float(pred.mean()), 3) if n else 0.0,
        "tree_depth": int(service.model.get_depth()),
        "tree_leaves": int(service.model.get_n_leaves()),
    }


def test_evaluation(service):
    """The same evaluation on the 20% test rows of bank.csv that train_model.py kept aside."""
    key = ("eval", id(service))
    if key not in _cache:
        df = load_dataset()
        if len(df) != service.dataset_rows:
            raise RuntimeError("bank.csv has changed since model_plain.json was made. "
                               "Run 'python export_plain_model.py' again.")
        _cache[key] = evaluate_frame(service, df.iloc[service.test_positions])
    return _cache[key]


def cost_benefit(service, call_cost=config.COST_PER_CALL, profit=config.PROFIT_PER_DEPOSIT, ev=None):
    """Profit of three strategies on the test set (or on `ev`, another evaluation), with editable money values."""
    ev = ev or test_evaluation(service)
    c = ev["confusion"]
    n, subs, flagged, tp = ev["test_rows"], ev["test_subscribers"], ev["flagged"], c["tp"]

    def row(name, calls, subscribers):
        return {"strategy": name, "calls": calls, "subscribers": subscribers,
                "profit": round(subscribers * profit - calls * call_cost, 2)}

    rows = [row("Call nobody", 0, 0), row("Call everyone", n, subs),
            row("Call only customers the model flags", flagged, tp)]
    # call cost at which flagged-only and call-everyone earn the same profit
    denominator = n - flagged
    break_even = round(profit * (subs - tp) / denominator, 2) if denominator else None
    return {"call_cost": call_cost, "profit_per_deposit": profit, "strategies": rows,
            "break_even_call_cost": break_even,
            "note": "The euro values are assumptions. Calls and subscribers are real test results."}


def feature_importance(service):
    pairs = sorted(zip(service.features, service.model.feature_importances_),
                   key=lambda p: p[1], reverse=True)
    return [{"feature": f, "importance": round(float(v), 3)} for f, v in pairs]
