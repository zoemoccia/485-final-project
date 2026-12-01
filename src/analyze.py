"""Feature analysis and error samples."""
from __future__ import annotations

import numpy as np
import pandas as pd


def confident_errors(test_df: pd.DataFrame, y, pred, proba, labels, n: int = 20) -> pd.DataFrame:
    y, pred = np.asarray(y), np.asarray(pred)
    conf = proba.max(axis=1)
    wrong = np.where(y != pred)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:n]
    out = pd.DataFrame({
        "text": test_df["text"].values[wrong],
        "gold": [labels[i] for i in y[wrong]],
        "pred": [labels[i] for i in pred[wrong]],
        "confidence": conf[wrong].round(4),
    })
    return out


def predictions_frame(test_df, y, pred, proba, labels) -> pd.DataFrame:
    df = pd.DataFrame({"row": np.arange(len(y)), "gold": np.asarray(y), "pred": np.asarray(pred),
                       "confidence": proba.max(axis=1).round(4)})
    for i, name in enumerate(labels):
        if i < proba.shape[1]:
            df[f"p_{name}"] = proba[:, i].round(4)
    return df


def lexicon_overlap(top: pd.DataFrame, lexicon: set[str], label: str, k: int = 50) -> float:
    """Share of a class's top-k features found in an annotated lexicon (BABE precision@k)."""
    feats = top[top["label"] == label].sort_values("rank").head(k)["feature"]
    if feats.empty:
        return float("nan")
    return float(np.mean([any(tok in lexicon for tok in f.split()) for f in feats]))
