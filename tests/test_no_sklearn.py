"""The dashboard must work even when Windows blocks scikit-learn and scipy.

Test 1 runs every page in a fresh Python where importing scikit-learn, scipy, joblib or
matplotlib raises the same kind of error your laptop showed ("Application Control policy").
Test 2 checks that the plain model gives the same answers as the scikit-learn model.

Run from the project folder:   python -m unittest -v
"""
import importlib.util
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

BLOCKED_RUN = textwrap.dedent("""
    import sys, importlib.abc, tempfile, pathlib
    sys.path.insert(0, sys.argv[1])
    BLOCKED = ("sklearn", "scipy", "joblib", "matplotlib", "seaborn")
    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError("DLL load failed while importing " + name + ": An Application Control policy has blocked this file.")
    sys.meta_path.insert(0, Block())
    from core import config
    config.DB_PATH = pathlib.Path(tempfile.mkdtemp()) / "t.db"
    from streamlit.testing.v1 import AppTest
    for page in ["home", "score", "records", "rank", "insights", "models"]:
        script = "import sys; sys.path.insert(0, %r)\\nfrom views import %s\\n%s.render()\\n" % (sys.argv[1], page, page)
        at = AppTest.from_string(script, default_timeout=120).run()
        print(page, "OK" if not at.exception else "ERROR " + str([e.value for e in at.exception]))
    from core import metrics
    from core.model_service import get_service
    service = get_service()
    customer = dict(age=35, job="management", marital="married", education="secondary", default="no",
                    balance=2500, housing="yes", loan="no", contact="cellular", day=15, month="mar",
                    campaign=2, pdays=90, previous=2, poutcome="success")
    result = service.score_customer(service.validate_customer(customer))
    print("score", result["decision"], result["score"], len(result["reasons"]) > 0)
    print("confusion", metrics.test_evaluation(service)["confusion"])
    print("loaded:", [m for m in BLOCKED if m in sys.modules])
""")


class WithoutScikitLearn(unittest.TestCase):
    def test_every_page_runs_when_sklearn_is_blocked(self):
        out = subprocess.run([sys.executable, "-c", BLOCKED_RUN, str(ROOT)], capture_output=True,
                             text=True, timeout=600)
        lines = [line for line in out.stdout.splitlines() if line.strip()]
        for page in ("home", "score", "records", "rank", "insights", "models"):
            self.assertIn(f"{page} OK", lines, out.stdout + out.stderr[-1500:])
        self.assertIn("score CALL 0.956 True", lines)
        self.assertIn("confusion {'tn': 645, 'fp': 156, 'fn': 58, 'tp': 46}", lines)
        self.assertEqual(lines[-1], "loaded: []")


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn is not installed")
class PlainModelMatchesScikitLearn(unittest.TestCase):
    def test_same_answers_for_every_customer(self):
        import json
        import warnings

        import joblib
        from core.plain_model import PlainModel

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            saved = joblib.load(ROOT / "model.joblib")
        plain = PlainModel.load(ROOT / "model_plain.json")
        data = pd.read_csv(ROOT / "bank.csv", sep=";").drop_duplicates()
        X = data.drop(columns=["y", "duration"])[plain.features].copy()
        for column, encoder in saved["encoders"].items():
            if column in X.columns:
                X[column] = encoder.transform(X[column])
                self.assertEqual(list(plain.encoders[column].classes_), [str(c) for c in encoder.classes_])
        original = saved["model"]
        np.testing.assert_allclose(plain.predict_proba(X), original.predict_proba(X), atol=1e-12)
        np.testing.assert_array_equal(plain.predict(X), original.predict(X))
        self.assertEqual((plain.get_depth(), plain.get_n_leaves()), (original.get_depth(), original.get_n_leaves()))
        np.testing.assert_allclose(plain.feature_importances_, original.feature_importances_)
        self.assertEqual(len(X), 4521)
        self.assertEqual(json.loads((ROOT / "model_plain.json").read_text())["dataset_rows"], 4521)


if __name__ == "__main__":
    unittest.main()
