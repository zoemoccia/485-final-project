"""Bag-of-n-grams vectorisers over pre-tokenised documents."""
from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def _identity(x):
    return x


def make_vectorizer(feat_cfg: dict):
    common = dict(
        analyzer="word",
        tokenizer=_identity,
        preprocessor=_identity,
        token_pattern=None,
        lowercase=False,
        ngram_range=tuple(feat_cfg.get("ngram_range", (1, 2))),
        min_df=feat_cfg.get("min_df", 2),
        max_df=feat_cfg.get("max_df", 1.0),
        max_features=feat_cfg.get("max_features"),
    )
    if feat_cfg.get("kind", "tfidf") == "count":
        return CountVectorizer(**common)
    return TfidfVectorizer(sublinear_tf=feat_cfg.get("sublinear_tf", True), **common)
