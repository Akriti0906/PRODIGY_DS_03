"""Creates the CSV files for the Power BI report from your real data and model.

Run from the project folder:   python powerbi/export_for_powerbi.py
Output: powerbi/data/*.csv  (comma separated, UTF-8, ready for Power BI "Get data > Text/CSV")
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from core import metrics
from core.model_service import get_service

OUT = ROOT / "powerbi" / "data"
OUT.mkdir(parents=True, exist_ok=True)

service = get_service()
df = metrics.load_dataset().reset_index(drop=True)

# the test rows (same 80:20 split as train_model.py) were saved in model_plain.json
enc = df.copy()
for col, e in service.encoders.items():
    enc[col] = e.transform(enc[col])
X = enc[service.features]
test_idx = set(service.test_positions.tolist())

scores = service.model.predict_proba(X)[:, 1].round(3)
pred = service.model.predict(X)

c = df.copy()
c.insert(0, "customer_id", range(1, len(c) + 1))
c["actual"] = c["y"].map({"yes": "Subscribed", "no": "Did not subscribe"})
c["age_group"] = pd.cut(c["age"], [0, 29, 44, 59, 200],
                        labels=["29 or younger", "30-44", "45-59", "60 and over"]).astype(str)
c["score"] = scores
c["decision"] = ["CALL" if p == 1 else "SKIP" for p in pred]
c["split"] = ["Test" if i in test_idx else "Train" for i in c.index]
actual_yes = (c["y"] == "yes").to_numpy()
pred_yes = (pred == 1)
c["result"] = [("True positive" if a else "False positive") if p else ("False negative" if a else "True negative")
               for a, p in zip(actual_yes, pred_yes)]
c.drop(columns=["y"]).to_csv(OUT / "customers_scored.csv", index=False)

ev = metrics.test_evaluation(service)
cm = ev["confusion"]
kpi = [("Customers studied", len(df)), ("Subscribed", int(actual_yes.sum())),
       ("Subscribe rate %", round(actual_yes.mean() * 100, 1)),
       ("Test customers", ev["test_rows"]), ("Test subscribers", ev["test_subscribers"]),
       ("Flagged (CALL) in test", ev["flagged"]), ("Subscribers found in test", cm["tp"]),
       ("Accuracy", ev["accuracy"]), ("Precision", ev["precision"]), ("Recall", ev["recall"]),
       ("F1", ev["f1"]), ("Fewer calls %", round(ev["fewer_calls_share"] * 100, 1)),
       ("Tree depth", ev["tree_depth"]), ("Tree leaves", ev["tree_leaves"])]
pd.DataFrame(kpi, columns=["metric", "value"]).to_csv(OUT / "kpis.csv", index=False)

pd.DataFrame(metrics.model_comparison()).to_csv(OUT / "model_comparison.csv", index=False)
pd.DataFrame(metrics.feature_importance(service)).to_csv(OUT / "feature_importance.csv", index=False)

rows = []
for dim, items in metrics.dataset_summary()["rates"].items():
    for r in items:
        rows.append({"dimension": dim, **r})
pd.DataFrame(rows).rename(columns={"rate": "subscribe_rate_pct"}).to_csv(OUT / "group_rates.csv", index=False)

cb = metrics.cost_benefit(service)
pd.DataFrame(cb["strategies"]).assign(call_cost=cb["call_cost"], profit_per_deposit=cb["profit_per_deposit"]) \
    .to_csv(OUT / "cost_benefit.csv", index=False)

print("Done:", ", ".join(sorted(p.name for p in OUT.glob("*.csv"))))
