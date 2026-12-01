# Beyond the Headline: Progress Report

November 29, 2026 · Covers Phase 0 (shared pipeline) and Phase 1 (AG News, RQ1)

## Summary

- **Phase 0 is done.** `python run.py --config configs/<name>.yaml` trains all six classifiers (majority baseline, Naive Bayes, Logistic Regression, unigram/bigram/trigram LMs, fastText-style NN). It writes metrics, bootstrap CIs, McNemar tests, confusion matrices, top features and error samples to `results/<experiment>/`.
- **Phase 1 is partly done.** Conditions A (title only) and C (title + description) have run on the full AG News data (120,000 train / 7,600 test). Condition B (description only) has a config but no results. None of the Phase 1 ablations have run.
- **Phases 2–4 have not started.** The configs for Fake/Real and BABE exist, but `data/raw/` holds only AG News.

## Phase 0: what exists

| Planned item | Status |
| --- | --- |
| Repo layout (`src/`, `configs/`, `results/`, `run.py`) | Done, matches the plan |
| Loaders, preprocessing, features | Done (`load.py`, `preprocess.py`, `features.py`) |
| Models behind one `fit/predict/top_features` interface | Done: baseline, NB, LR, 3 LMs, fastText NN |
| Tuning on training data only (`tune.py`) | Done, CV on a 20k subsample, then refit on all training data |
| Evaluation: macro-F1, bootstrap CI, McNemar, timings | Done (`evaluate.py`) |
| Feature and error analysis | Done (`analyze.py`) |
| Toy smoke test | Done (`configs/toy.yaml`) |
| README | Done |

Configs are ready for every later phase: Phase 1 (3), Phase 2 (4), Phase 3 (1). The README also documents overrides for learning curves (`data.train_fraction`) and n-gram ablations (`features.ngram_range`).

## Phase 1: AG News results

Test set: 7,600 articles, 1,900 per class. Majority baseline: 25% accuracy, 0.100 macro-F1. Values in brackets are bootstrap 95% CIs on macro-F1.

| Model | A: title only (macro-F1) | C: title + description (macro-F1) | Gain (pp) |
| --- | --- | --- | --- |
| Logistic Regression | 0.8735 [0.867, 0.881] | 0.9237 [0.918, 0.930] | +5.0 |
| fastText NN | 0.8698 [0.862, 0.877] | 0.9199 [0.914, 0.926] | +5.0 |
| Trigram LM | 0.8612 [0.853, 0.868] | 0.9121 [0.906, 0.918] | +5.1 |
| Bigram LM | 0.8621 [0.854, 0.870] | 0.9097 [0.904, 0.916] | +4.8 |
| Naive Bayes | 0.8664 [0.859, 0.874] | 0.9075 [0.901, 0.914] | +4.1 |
| Unigram LM | 0.8665 [0.859, 0.874] | 0.8985 [0.892, 0.906] | +3.2 |
| Majority baseline | 0.1000 | 0.1000 | – |

Draft answer to RQ1: adding the description raises macro-F1 by about 3 to 5 points for every model. The headline alone is already enough for about 86–87%, so most of the signal is in the title.

What the results show:

1. **The gain is consistent.** Every model gains 3–5 points, and the title-only and full-text CIs don't overlap for any model. I haven't computed CIs on the gain itself.
2. **Word order matters only with more text.** Title only: unigram LM (0.8665) ≥ bigram (0.8621) ≥ trigram (0.8612), so order doesn't help. Title + description: trigram (0.9121) > bigram (0.9097) > unigram (0.8985), so order helps by about 1.4 points. The McNemar test says unigram vs. bigram/trigram is significant at p < 1e-4 on full text. Bigram vs. trigram is not (p = 0.16).
3. **LR leads on both inputs, but the top models are close.** On full text, LR vs. NN has p = 0.04, which is borderline. LR beats NB, all three LMs, and the NN on title-only. Differences among NB, bigram LM and trigram LM are mostly not significant.
4. **Business ↔ Sci/Tech is the main confusion**, as the plan predicted. For LR, those two off-diagonal cells total 313 errors on titles and 246 on full text (about 21% fewer).
5. **Efficiency.** Training takes 3 to 64 seconds per model. The n-gram LMs are the slowest at prediction (up to 3.7 s for the trigram, vs. 0.2 s for LR/NB/NN).

### Things to watch

- **Source tags look like shortcuts.** The top World features for LR include `afp`, `afp afp` and `canadian press`, and several of the most confident errors are "(Reuters)" strings. This supports running the planned source-tag check.
- **Some "errors" are label noise or ambiguity.** For example, "Argentina Basketball Coach Magnano Quits" is labeled World and predicted Sports, which is arguably right. These are good qualitative examples for the report.
- **`results/LOG.md` is messy.** Its first 7 rows look like a small trial run (baseline accuracy 0.274 instead of 0.250, scores of 0.68 to 0.72), but they are labeled `agnews_title`. They sit above the real title-only rows with the same label. The file also has no header row. Delete or relabel those 7 rows before sharing.

## Remaining Phase 1 work

- [ ] Run condition B (`configs/agnews_desc.yaml`) to separate "more text" from "different text"
- [ ] Combined results table (5 models × 3 conditions) and the A-vs-C bar chart
- [ ] Bootstrap CIs on the A→C gap
- [ ] Top-features table (LR and NB) with outlet artifacts flagged
- [ ] The 20 headline-only errors that full text fixes (compare `predictions.csv` between A and C)
- [ ] Optional ablations: n-gram range, learning curve, source-tag removal

## Overall status against the plan

| Phase | Status |
| --- | --- |
| 0. Shared pipeline | Done |
| 1. AG News (RQ1) | About 70%: A and C done; B, charts, ablations, and error comparison to go |
| 2. Fake/Real (RQ2) | Not started; data not downloaded |
| 3. BABE (RQ3) | Not started; data not downloaded |
| 4. Cross-dataset comparison | Not started; depends on Phases 2–3 |

Still open from the plan: due dates, team size and phase ownership. Fake/Real and BABE can run in parallel once someone downloads the data.

## Files to share with your group

**Share these (small, self-contained):**

| File | Why |
| --- | --- |
| `Beyond_the_Headline_Plan.md` | The shared plan |
| `README.md` | How to set up and run everything |
| `Progress_Report.md` | This report |
| `requirements.txt`, `run.py`, `src/`, `configs/` | The full pipeline, so teammates can run Phases 2–3 |
| `scripts/download_agnews.py`, `scripts/make_toy_data.py` | Data download and smoke test |
| `results/agnews_title/summary.md` and `results/agnews_full/summary.md` | The headline results tables (also as `summary.csv`) |
| `results/*/mcnemar.csv`, `results/*/data_stats.json` | Significance tests and dataset stats for the report |
| `results/agnews_full/logreg/` (`confusion.png`, `top_features.csv`, `errors.csv`) and the same for `agnews_title` | Best model's confusion matrix, features and errors |
| `results/LOG.md` | After cleaning up the smoke-test rows |

**Share on request, or skip:**

| File | Why |
| --- | --- |
| Other models' folders under `results/` | Same layout as LR. Teammates only need them for their own analysis. |
| `predictions.csv` per model | Needed for Phase 4 and the A-vs-C error comparison |
| `run.log` | Only useful for debugging |
| `data/raw/` (about 800 MB) | Don't send it. Teammates can re-download with `scripts/download_agnews.py`. |
