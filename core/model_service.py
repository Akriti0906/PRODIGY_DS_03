"""Loads the trained model and scores customers.

This is the web-friendly version of the scoring logic in predict.py
(predict.py itself is left unchanged).
"""
import math
import subprocess
import sys
import threading

import pandas as pd

from . import config
from .plain_model import PlainModel


class ValidationError(Exception):
    """Raised when user input is wrong. `details` is a list of plain messages."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.message = message
        self.details = details or []


def _make_plain_model():
    """model_plain.json is missing: run export_plain_model.py to create it (that needs scikit-learn)."""
    result = subprocess.run([sys.executable, str(config.EXPORT_SCRIPT)], cwd=config.BASE_DIR,
                            capture_output=True, text=True, timeout=900)
    if result.returncode != 0 or not config.PLAIN_MODEL.exists():
        raise RuntimeError("model_plain.json is missing and could not be created. Copy it from the project "
                           "download, or run 'python export_plain_model.py' on a computer where "
                           "train_model.py works.\n" + result.stderr[-1200:])


class ModelService:
    def __init__(self):
        if not config.PLAIN_MODEL.exists():
            _make_plain_model()
        plain = PlainModel.load(config.PLAIN_MODEL)
        self.model = plain                       # the decision tree
        self.encoders = plain.encoders           # words <-> numbers for the text columns
        self.features = plain.features           # the 15 inputs, in training order
        self.test_positions = plain.test_positions   # rows of bank.csv that were the 20% test part
        self.dataset_rows = plain.dataset_rows
        self.status = {"source": "model_plain.json (from your model.joblib)", **plain.info}
        self.fields = self._build_fields()
        self._by_name = {f["name"]: f for f in self.fields}

    # ---------- field definitions (used by the form and by validation) ----------
    def _build_fields(self):
        fields = []
        by_name = {f["name"]: dict(f) for f in config.FIELDS}
        for name in self.features:
            field = by_name[name]
            if name in self.encoders:
                field["kind"] = "choice"
                field["options"] = [str(c) for c in self.encoders[name].classes_]
            fields.append(field)
        return fields

    # ---------- validation ----------
    def validate_customer(self, data):
        """Check one customer. Returns a clean dict or raises ValidationError."""
        if not isinstance(data, dict):
            raise ValidationError("Send the customer details as a JSON object.")
        clean, errors = {}, []
        for field in self.fields:
            name = field["name"]
            value = data.get(name)
            if value is None or (isinstance(value, str) and value.strip() == ""):
                errors.append(f"{field['label']}: this field is required.")
                continue
            if field["kind"] == "choice":
                text = str(value).strip().lower()
                if text not in field["options"]:
                    errors.append(f"{field['label']}: '{value}' is not allowed. "
                                  f"Choose one of: {', '.join(field['options'])}.")
                else:
                    clean[name] = text
            else:
                number = self._whole_number(value)
                if number is None:
                    errors.append(f"{field['label']}: please enter a whole number.")
                elif not field["min"] <= number <= field["max"]:
                    errors.append(f"{field['label']}: must be between {field['min']} "
                                  f"and {field['max']}.")
                else:
                    clean[name] = number
        if errors:
            raise ValidationError("Some details are missing or wrong.", errors)
        return clean

    @staticmethod
    def _whole_number(value):
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if math.isnan(number) or math.isinf(number) or number != int(number):
            return None
        return int(number)

    # ---------- scoring ----------
    def encode_frame(self, frame):
        """Turn a DataFrame of clean customers into the numeric table the model expects."""
        X = frame[self.features].copy()
        for column, encoder in self.encoders.items():
            if column in X.columns:
                X[column] = encoder.transform(X[column])
        return X

    def score_customer(self, clean):
        """Score one validated customer."""
        X = self.encode_frame(pd.DataFrame([clean]))
        prediction = int(self.model.predict(X)[0])
        score = float(self.model.predict_proba(X)[0][1])
        return {
            "decision": "CALL" if prediction == 1 else "SKIP",
            "label": "Worth calling" if prediction == 1 else "Not a priority",
            "score": round(score, 3),
            "reasons": self.explain(X.iloc[0], clean),
        }

    def score_frame(self, X):
        """Score many already-encoded customers. Returns (scores, decisions)."""
        scores = self.model.predict_proba(X)[:, 1].round(3)
        decisions = ["CALL" if p == 1 else "SKIP" for p in self.model.predict(X)]
        return scores, decisions

    # ---------- plain-language explanation of the tree path ----------
    def explain(self, encoded_row, clean):
        tree = self.model.tree_
        node, steps = 0, []
        values = encoded_row[self.features].to_numpy(dtype=float)
        while tree.children_left[node] != -1:
            feature = self.features[tree.feature[node]]
            threshold = tree.threshold[node]
            went_left = values[tree.feature[node]] <= threshold
            steps.append(self._describe_step(feature, threshold, went_left, clean[feature]))
            node = tree.children_left[node] if went_left else tree.children_right[node]
        return steps

    def _describe_step(self, feature, threshold, went_left, actual):
        label = self._by_name[feature]["label"]
        if feature in self.encoders:
            classes = [str(c) for c in self.encoders[feature].classes_]
            cut = math.floor(threshold)
            chosen = [c for i, c in enumerate(classes) if (i <= cut) == went_left]
            others = [c for c in classes if c not in chosen]
            if len(chosen) <= len(others):
                return f"{label} is {self._join(chosen, 'or')} (customer: {actual})"
            return f"{label} is not {self._join(others, 'or')} (customer: {actual})"
        cut = math.floor(threshold)
        if went_left:
            return f"{label} is {cut} or less (customer: {actual})"
        return f"{label} is {cut + 1} or more (customer: {actual})"

    @staticmethod
    def _join(items, word):
        if len(items) <= 1:
            return "".join(items)
        return ", ".join(items[:-1]) + f" {word} " + items[-1]


_service = None
_lock = threading.Lock()


def get_service():
    """One shared ModelService for the whole app (created on first use)."""
    global _service
    with _lock:
        if _service is None:
            _service = ModelService()
        return _service
