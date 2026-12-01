"""Logistic Regression over TF-IDF n-grams."""
import numpy as np
from sklearn.linear_model import LogisticRegression

from .base import SklearnTextModel, top_from_matrix


class LogReg(SklearnTextModel):
    def make_clf(self):
        return LogisticRegression(
            C=self.params.get("C", 1.0),
            max_iter=self.params.get("max_iter", 2000),
            class_weight=self.params.get("class_weight"),
            solver="liblinear" if self.params.get("solver") == "liblinear" else "lbfgs",
        )

    def top_features(self, k, labels):
        coef = self.clf.coef_
        if coef.shape[0] == 1:                       # binary: one row, positive = classes_[1]
            coef = np.vstack([-coef[0], coef[0]])
        return top_from_matrix(coef, self.vec.get_feature_names_out(), self.classes_, labels, k)
