"""Metrics, confidence intervals, significance tests and confusion-matrix plots."""
from __future__ import annotations

import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def metrics(y, pred, labels: list[str]) -> dict:
    classes = np.arange(len(labels))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, pred, labels=classes, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "per_class": {labels[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                  "f1": float(f[i]), "support": int(s[i])} for i in classes},
    }


def bootstrap_ci(y, pred, n: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.RandomState(seed)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        acc.append(accuracy_score(y[i], pred[i]))
        f1.append(f1_score(y[i], pred[i], average="macro", zero_division=0))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {"accuracy_ci": [float(np.percentile(acc, lo)), float(np.percentile(acc, hi))],
            "macro_f1_ci": [float(np.percentile(f1, lo)), float(np.percentile(f1, hi))]}


def mcnemar(y, p1, p2) -> dict:
    """McNemar's test on paired predictions. Exact binomial when discordant pairs < 25."""
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    b = int(((p1 == y) & (p2 != y)).sum())
    c = int(((p1 != y) & (p2 == y)).sum())
    if b + c == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    if b + c < 25:
        pv = binomtest(b, b + c, 0.5).pvalue
    else:
        stat = (abs(b - c) - 1) ** 2 / (b + c)
        pv = chi2.sf(stat, 1)
    return {"b": b, "c": c, "p_value": float(pv)}


def mcnemar_table(y, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(preds, 2):
        r = mcnemar(y, preds[a], preds[b])
        rows.append({"model_a": a, "model_b": b, "a_right_b_wrong": r["b"],
                     "a_wrong_b_right": r["c"], "p_value": r["p_value"]})
    return pd.DataFrame(rows)


def plot_confusion(y, pred, labels, path, title=""):
    cm = confusion_matrix(y, pred, labels=np.arange(len(labels)))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 2.5, 1.1 * len(labels) + 2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(path.replace(".png", ".csv"))
