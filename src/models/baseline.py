"""Majority-class baseline."""
import numpy as np
from sklearn.dummy import DummyClassifier

from .base import TextClassifier


class Baseline(TextClassifier):
    def fit(self, docs, y):
        self.clf = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y), 1)), y)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, docs):
        return self.clf.predict_proba(np.zeros((len(docs), 1)))
