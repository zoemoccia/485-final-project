"""Multinomial Naive Bayes over bag-of-n-grams."""
from sklearn.naive_bayes import MultinomialNB

from .base import SklearnTextModel, one_vs_rest_ratio, top_from_matrix


class NaiveBayes(SklearnTextModel):
    def make_clf(self):
        return MultinomialNB(alpha=self.params.get("alpha", 1.0))

    def top_features(self, k, labels):
        # Log-probability ratio: log p(w|c) - log p(w|other classes)
        scores = one_vs_rest_ratio(self.clf.feature_log_prob_)
        return top_from_matrix(scores, self.vec.get_feature_names_out(), self.classes_, labels, k)
