"""The decision tree as plain numbers (read from model_plain.json). Needs only numpy and pandas.

It answers the same questions as the scikit-learn tree: predict, predict_proba, depth, leaves
and feature importances. tests/test_records.py compares it with scikit-learn row by row.
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd


class PlainEncoder:
    """Turns the words of one column into the numbers the tree was trained on (like LabelEncoder)."""

    def __init__(self, classes):
        self.classes_ = list(classes)
        self._number = {word: i for i, word in enumerate(self.classes_)}

    def transform(self, values):
        numbers = pd.Series(values).map(self._number)
        if numbers.isna().any():
            unknown = sorted(set(pd.Series(values)[numbers.isna()].astype(str)))
            raise ValueError(f"y contains previously unseen labels: {unknown}")
        return numbers.to_numpy(dtype=int)


class PlainModel:
    def __init__(self, data):
        tree = data["tree"]
        self.features = list(data["features"])
        self.encoders = {name: PlainEncoder(classes) for name, classes in data["encoders"].items()}
        self.classes_ = np.array(data["classes"])
        self.tree_ = SimpleNamespace(
            children_left=np.array(tree["children_left"]), children_right=np.array(tree["children_right"]),
            feature=np.array(tree["feature"]), threshold=np.array(tree["threshold"], dtype=float),
            value=np.array(tree["value"], dtype=float))
        self._depth, self._leaves = int(data["depth"]), int(data["leaves"])
        self.feature_importances_ = np.array(data["feature_importances"])
        self.dataset_rows = int(data["dataset_rows"])
        self.test_positions = np.array(data["test_positions"], dtype=int)
        self.info = {"created": data["created"], "built_from": data["source"],
                     "built_with_sklearn": data["sklearn_version"]}

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle))

    def get_depth(self):
        return self._depth

    def get_n_leaves(self):
        return self._leaves

    def apply(self, X):
        """For every customer, walk down the tree and return the leaf it ends in."""
        # scikit-learn compares float32 customer values with the float64 threshold
        X = np.asarray(X, dtype=np.float32).astype(np.float64)
        t = self.tree_
        node = np.zeros(len(X), dtype=int)
        while True:
            moving = t.children_left[node] != -1              # customers not yet in a leaf
            if not moving.any():
                return node
            rows = np.flatnonzero(moving)
            current = node[rows]
            left = X[rows, t.feature[current]] <= t.threshold[current]
            node[rows] = np.where(left, t.children_left[current], t.children_right[current])

    def predict_proba(self, X):
        counts = self.tree_.value[self.apply(X)]
        return counts / counts.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
