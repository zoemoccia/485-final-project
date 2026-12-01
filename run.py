"""Train and evaluate every model in a config.

    python run.py --config configs/agnews_title.yaml
    python run.py --config configs/toy.yaml --models naive_bayes,logreg
    python run.py --config configs/babe.yaml --limit 500       # quick debug run

Writes results/<experiment>/:
    summary.csv / summary.md       one row per model (accuracy, macro P/R/F1 + 95% CIs, times)
    mcnemar.csv                    pairwise significance tests
    data_stats.json                split sizes, class balance, average length
    <model>/metrics.json           full metrics, chosen hyperparameters, tuning table
    <model>/confusion.png|csv      confusion matrix
    <model>/top_features.csv       most class-indicative features
    <model>/errors.csv             most confident wrong predictions
    <model>/predictions.csv        per-example predictions (for Phase 4 analyses)
and appends one line per model to results/LOG.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.analyze import confident_errors, lexicon_overlap, predictions_frame
from src.config import load_config, set_seed
from src.evaluate import bootstrap_ci, mcnemar_table, metrics, plot_confusion
from src.load import load
from src.models import build
from src.preprocess import tokenize_all
from src.tune import tune_and_fit


class Logger:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def data_stats(train, test, labels, train_docs, test_docs):
    def counts(df):
        return {labels[int(k)]: int(v) for k, v in df["label"].value_counts().sort_index().items()}
    return {
        "n_train": len(train), "n_test": len(test),
        "train_class_counts": counts(train), "test_class_counts": counts(test),
        "majority_share_test": float(test["label"].value_counts(normalize=True).max()),
        "avg_tokens_train": float(np.mean([len(d) for d in train_docs])),
        "avg_tokens_test": float(np.mean([len(d) for d in test_docs])),
        "empty_docs_train": int(sum(len(d) == 0 for d in train_docs)),
    }


def full_cv(cfg, spec, params, docs, y, folds):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg["seed"])
    scores = []
    for tr, va in skf.split(np.zeros(len(y)), y):
        m = build(cfg, spec, **params).fit([docs[i] for i in tr], y[tr])
        scores.append(metrics(y[va], m.predict([docs[i] for i in va]), cfg["_labels"])["macro_f1"])
    return float(np.mean(scores)), float(np.std(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", help="comma-separated model names to run (default: all in config)")
    ap.add_argument("--limit", type=int, help="cap training size (test gets limit/4) for quick runs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.limit:
        cfg["data"]["limit"] = args.limit
    set_seed(cfg["seed"])
    out = os.path.join("results", cfg["experiment"])
    os.makedirs(out, exist_ok=True)
    log = Logger(os.path.join(out, "run.log"))
    log(f"=== {cfg['experiment']}  ({dt.datetime.now():%Y-%m-%d %H:%M})")

    train, test, labels = load(cfg)
    cfg["_labels"] = labels
    t0 = time.time()
    train_docs, test_docs = tokenize_all(train["text"], cfg), tokenize_all(test["text"], cfg)
    y_tr, y_te = train["label"].to_numpy(), test["label"].to_numpy()
    stats = data_stats(train, test, labels, train_docs, test_docs)
    log(f"data: {stats['n_train']} train / {stats['n_test']} test, "
        f"avg {stats['avg_tokens_train']:.1f} tokens, tokenised in {time.time() - t0:.1f}s")
    with open(os.path.join(out, "data_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    lexicon = None
    if "biased_words" in train.columns:
        lexicon = {t for ws in train["biased_words"] for w in ws for t in w.lower().split()}

    specs = cfg["models"]
    if args.models:
        wanted = set(args.models.split(","))
        specs = [s for s in specs if s["name"] in wanted]

    rows, preds = [], {}
    for spec in specs:
        name = spec["name"]
        log(f"\n--- {name}")
        mdir = os.path.join(out, name)
        os.makedirs(mdir, exist_ok=True)
        t0 = time.time()
        model, params, table = tune_and_fit(cfg, spec, train_docs, y_tr, log=log)
        train_time = time.time() - t0
        t0 = time.time()
        proba = model.predict_proba(test_docs)
        pred = model.classes_[np.argmax(proba, axis=1)]
        pred_time = time.time() - t0

        m = metrics(y_te, pred, labels)
        m.update(bootstrap_ci(y_te, pred, cfg["eval"]["bootstrap"], cfg["seed"]))
        m.update({"model": name, "type": spec["type"], "params": {**(spec.get("params") or {}), **params},
                  "tuning": table, "train_time_s": round(train_time, 2), "predict_time_s": round(pred_time, 2)})
        if hasattr(model, "history"):
            m["nn_history"] = model.history

        top = model.top_features(cfg["eval"]["n_top_features"], labels)
        top.to_csv(os.path.join(mdir, "top_features.csv"), index=False)
        if lexicon is not None and not top.empty:
            top50 = model.top_features(50, labels)
            m["biased_lexicon_precision_at_50"] = lexicon_overlap(top50, lexicon, labels[1], 50)

        if cfg["eval"].get("full_cv"):
            all_docs, all_y = train_docs + test_docs, np.concatenate([y_tr, y_te])
            mu, sd = full_cv(cfg, spec, params, all_docs, all_y, cfg["tune"]["cv_folds"])
            m["full_cv_macro_f1"] = {"mean": mu, "std": sd}
            log(f"    full-data {cfg['tune']['cv_folds']}-fold CV macro-F1 = {mu:.4f} ± {sd:.4f}")

        with open(os.path.join(mdir, "metrics.json"), "w") as f:
            json.dump(m, f, indent=2, default=str)
        plot_confusion(y_te, pred, labels, os.path.join(mdir, "confusion.png"), f"{cfg['experiment']} · {name}")
        confident_errors(test, y_te, pred, proba, labels, cfg["eval"]["n_errors"]).to_csv(
            os.path.join(mdir, "errors.csv"), index=False)
        predictions_frame(test, y_te, pred, proba, labels).to_csv(os.path.join(mdir, "predictions.csv"), index=False)

        preds[name] = pred
        lo, hi = m["macro_f1_ci"]
        log(f"    params={params}  acc={m['accuracy']:.4f}  macro-F1={m['macro_f1']:.4f} [{lo:.4f}, {hi:.4f}]  "
            f"train {train_time:.1f}s, predict {pred_time:.1f}s")
        rows.append({"model": name, "accuracy": m["accuracy"], "macro_precision": m["macro_precision"],
                     "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"],
                     "macro_f1_ci_low": lo, "macro_f1_ci_high": hi,
                     **({"full_cv_macro_f1": m["full_cv_macro_f1"]["mean"],
                         "full_cv_std": m["full_cv_macro_f1"]["std"]} if "full_cv_macro_f1" in m else {}),
                     "params": json.dumps(params), "train_time_s": m["train_time_s"],
                     "predict_time_s": m["predict_time_s"]})

    summary = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"# {cfg['experiment']}\n\n")
        f.write(summary.round(4).to_markdown(index=False) if _has_tabulate() else summary.round(4).to_string(index=False))
        f.write("\n")
    if len(preds) > 1:
        mcnemar_table(y_te, preds).to_csv(os.path.join(out, "mcnemar.csv"), index=False)

    with open(os.path.join("results", "LOG.md"), "a") as f:
        for r in rows:
            f.write(f"| {dt.date.today()} | {cfg['experiment']} | {r['model']} | "
                    f"acc {r['accuracy']:.4f} | macro-F1 {r['macro_f1']:.4f} | {r['params']} |\n")
    log("\n" + summary[["model", "accuracy", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
                        "train_time_s"]].round(4).to_string(index=False))
    log(f"\nresults written to {out}/")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
