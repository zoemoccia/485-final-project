"""Common interface every model implements.

    m = Model(cfg, **params)
    m.fit(docs, y)              docs = list of token lists, y = int array
    m.predict(docs)             -> int array
    m.predict_proba(docs)       -> (n_docs, n_classes) array, rows sum to 1
    m.top_features(k, labels)   -> DataFrame[label, rank, feature, score]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import make_vectorizer


class TextClassifier:
    def __init__(self, cfg: dict, **params):
        self.cfg = cfg
        self.params = params

    def fit(self, docs, y):
        raise NotImplementedError

    def predict_proba(self, docs) -> np.ndarray:
        raise NotImplementedError

    def predict(self, docs) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(docs), axis=1)]

    def top_features(self, k: int, labels: list[str]) -> pd.DataFrame:
        return pd.DataFrame(columns=["label", "rank", "feature", "score"])


def features_cfg(cfg: dict, params: dict) -> dict:
    """Global features config, optionally overridden per model via params.features."""
    out = dict(cfg["features"])
    out.update(params.get("features") or {})
    return out


def top_from_matrix(scores: np.ndarray, vocab: np.ndarray, classes, labels, k: int) -> pd.DataFrame:
    """scores: (n_classes, n_features) where higher = more indicative of that class."""
    rows = []
    for ci, c in enumerate(classes):
        order = np.argsort(-scores[ci])[:k]
        for r, j in enumerate(order, 1):
            rows.append({"label": labels[int(c)], "rank": r, "feature": vocab[j], "score": float(scores[ci, j])})
    return pd.DataFrame(rows)


def one_vs_rest_ratio(logp: np.ndarray) -> np.ndarray:
    """log p(w|c) - log of mean p(w|other classes). For two classes this is the usual log ratio."""
    out = np.empty_like(logp)
    for c in range(logp.shape[0]):
        others = np.delete(logp, c, axis=0)
        out[c] = logp[c] - np.log(np.exp(others).mean(axis=0))
    return out


class SklearnTextModel(TextClassifier):
    """Vectoriser + sklearn classifier. The vectoriser is refit inside every fit() call,
    so cross-validation never leaks test-fold vocabulary or IDF statistics."""

    def make_clf(self):
        raise NotImplementedError

    def fit(self, docs, y):
        self.vec = make_vectorizer(features_cfg(self.cfg, self.params))
        X = self.vec.fit_transform(docs)
        self.clf = self.make_clf()
        self.clf.fit(X, y)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, docs):
        return self.clf.predict_proba(self.vec.transform(docs))
