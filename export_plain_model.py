"""Converts your trained model (model.joblib) into a plain file, model_plain.json.

Why: the dashboard then needs only numpy and pandas to score customers. It does not import
scikit-learn or scipy, which some Windows security policies block.

Run it (needs scikit-learn, so use a computer where train_model.py works) whenever you
train the model again:

    python export_plain_model.py

The file stores the decision tree as plain lists: for every node the feature, the threshold,
the left and right child, and the counts of 'no' and 'yes' customers.
"""
import json
import shutil
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
OUT_FILE = BASE / "model_plain.json"


def load_saved_model():
    """Load model.joblib. If it was saved by another scikit-learn version, retrain inside
    app_data/ with YOUR train_model.py (your original files stay untouched)."""
    for path in (BASE / "model.joblib", BASE / "app_data" / "model.joblib"):
        if not path.exists():
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                saved = joblib.load(path)
            except Exception:
                continue
        if not any(issubclass(w.category, InconsistentVersionWarning) for w in caught):
            return saved, path.name
    app_data = BASE / "app_data"
    app_data.mkdir(exist_ok=True)
    shutil.copy(BASE / "bank.csv", app_data / "bank.csv")
    result = subprocess.run([sys.executable, str(BASE / "train_model.py")], cwd=app_data,
                            capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise SystemExit("Retraining failed:\n" + result.stderr[-1500:])
    return joblib.load(app_data / "model.joblib"), "app_data/model.joblib (retrained)"


def main():
    saved, source = load_saved_model()
    model, encoders, features = saved["model"], saved["encoders"], list(saved["features"])
    tree = model.tree_

    # The same 80:20 split as train_model.py: remember which rows were the test rows.
    data = pd.read_csv(BASE / "bank.csv", sep=";").drop_duplicates()
    target = encoders["y"].transform(data["y"])
    positions = np.arange(len(data))
    _, test_positions = train_test_split(positions, test_size=0.2, random_state=42, stratify=target)

    plain = {
        "format": 1,
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "sklearn_version": sklearn.__version__,
        "features": features,
        "encoders": {name: [str(c) for c in enc.classes_] for name, enc in encoders.items()},
        "classes": [int(c) for c in model.classes_],
        "tree": {
            "children_left": tree.children_left.tolist(),
            "children_right": tree.children_right.tolist(),
            "feature": tree.feature.tolist(),
            "threshold": tree.threshold.tolist(),
            "value": tree.value[:, 0, :].tolist(),       # counts of 'no' and 'yes' in every node
        },
        "depth": int(model.get_depth()),
        "leaves": int(model.get_n_leaves()),
        "feature_importances": model.feature_importances_.tolist(),
        "dataset_rows": int(len(data)),
        "test_positions": sorted(int(p) for p in test_positions),
    }
    OUT_FILE.write_text(json.dumps(plain), encoding="utf-8")
    print(f"Saved {OUT_FILE.name} from {source}: depth {plain['depth']}, {plain['leaves']} leaves, "
          f"{len(plain['test_positions'])} test rows.")


if __name__ == "__main__":
    main()
