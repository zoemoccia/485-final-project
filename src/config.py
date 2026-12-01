"""Experiment configuration: defaults + YAML overrides."""
from __future__ import annotations

import copy
import os
import random

import numpy as np
import yaml

# Every model the study compares. A config can replace this list with its own `models:` block.
DEFAULT_MODELS = [
    {"name": "baseline", "type": "baseline"},
    {"name": "naive_bayes", "type": "nb",
     "params": {"features": {"kind": "count"}},
     "grid": {"alpha": [0.01, 0.1, 0.5, 1.0]}},
    {"name": "logreg", "type": "logreg",
     "grid": {"C": [0.1, 1.0, 10.0]}},
    {"name": "lm_unigram", "type": "ngram_lm",
     "params": {"n": 1, "smoothing": "add_k"},
     "grid": {"k": [0.01, 0.1, 1.0]}},
    {"name": "lm_bigram", "type": "ngram_lm",
     "params": {"n": 2, "smoothing": "kn"},
     "grid": {"d": [0.5, 0.75, 0.9]}},
    {"name": "lm_trigram", "type": "ngram_lm",
     "params": {"n": 3, "smoothing": "kn"},
     "grid": {"d": [0.5, 0.75, 0.9]}},
    {"name": "fasttext_nn", "type": "fasttext",
     "params": {"dim": 64, "epochs": 10, "batch_size": 64, "bigram_buckets": 200000,
                "dropout": 0.2, "patience": 2},
     "grid": {"lr": [0.002, 0.005]}},
]

DEFAULTS = {
    "experiment": "unnamed",
    "seed": 42,
    "data": {
        "dataset": "csv",          # ag_news | fake_real | babe | csv
        "input": "text",           # dataset-specific field choice, e.g. title | description | title_description
        "test_size": 0.2,          # only for datasets without an official split
        "train_fraction": 1.0,     # < 1.0 for learning curves (Phase 4)
        "limit": None,             # cap train/test sizes for quick runs
    },
    "preprocess": {
        "lowercase": True,
        "tokenizer": "regex",      # regex | nltk
        "remove_stopwords": False,
        "replace_numbers": True,
        "keep_punct": [],          # e.g. ["!", "?"] to keep as tokens (useful for fake news style)
    },
    "features": {                  # default for TF-IDF models; models may override in params.features
        "kind": "tfidf",
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_df": 1.0,
        "sublinear_tf": True,
    },
    "tune": {
        "cv_folds": 5,
        "subsample": 20000,        # tune on at most this many training docs, then refit on all
        "metric": "macro_f1",
    },
    "eval": {
        "bootstrap": 1000,
        "full_cv": False,          # also report k-fold CV on train+test (use for BABE)
        "n_errors": 20,
        "n_top_features": 20,
    },
    "models": DEFAULT_MODELS,
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if k != "models" and isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str) -> dict:
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    cfg = _deep_merge(DEFAULTS, user)
    if cfg["experiment"] == "unnamed":
        cfg["experiment"] = os.path.splitext(os.path.basename(path))[0]
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
