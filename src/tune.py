"""Hyperparameter tuning on training data only.

sklearn models and n-gram LMs: stratified k-fold CV (optionally on a subsample).
fastText NN: each setting is trained once with its internal validation split and the
setting with the best validation macro-F1 is kept (CV would be needlessly slow).
"""
from __future__ import annotations

import itertools
import time

import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold

from .models import build


def _grid(spec):
    g = spec.get("grid") or {}
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(g[k] for k in keys))] or [{}]


def _score(y, pred, metric):
    return accuracy_score(y, pred) if metric == "accuracy" else f1_score(y, pred, average="macro")


def tune_and_fit(cfg, spec, docs, y, log=print):
    """Returns (fitted_model, best_params, tuning_table)."""
    t = cfg["tune"]
    grid = _grid(spec)
    y = np.asarray(y)
    table = []

    if spec["type"] == "fasttext":
        best = None
        for params in grid:
            m = build(cfg, spec, **params).fit(docs, y)
            table.append({**params, "val_macro_f1": m.best_val_f1, "epochs_run": len(m.history)})
            log(f"    {params} val macro-F1={m.best_val_f1:.4f}")
            if best is None or m.best_val_f1 > best[0]:
                best = (m.best_val_f1, params, m)
        return best[2], best[1], table

    if len(grid) > 1:
        rng = np.random.RandomState(cfg["seed"])
        idx = np.arange(len(docs))
        if t.get("subsample") and len(idx) > t["subsample"]:
            idx = rng.permutation(idx)[: t["subsample"]]
        sub_docs, sub_y = [docs[i] for i in idx], y[idx]
        skf = StratifiedKFold(n_splits=t["cv_folds"], shuffle=True, random_state=cfg["seed"])
        folds = list(skf.split(np.zeros(len(sub_y)), sub_y))
        for params in grid:
            t0 = time.time()
            scores = []
            for tr, va in folds:
                m = build(cfg, spec, **params).fit([sub_docs[i] for i in tr], sub_y[tr])
                scores.append(_score(sub_y[va], m.predict([sub_docs[i] for i in va]), t["metric"]))
            table.append({**params, "cv_mean": float(np.mean(scores)), "cv_std": float(np.std(scores))})
            log(f"    {params} CV {t['metric']}={np.mean(scores):.4f} ± {np.std(scores):.4f} ({time.time() - t0:.1f}s)")
        best_params = max(table, key=lambda r: r["cv_mean"])
        best_params = {k: best_params[k] for k in grid[0]}
    else:
        best_params = grid[0]
    model = build(cfg, spec, **best_params).fit(docs, y)
    return model, best_params, table
