# Beyond the Headline: shared pipeline (Phase 0)

One command trains and evaluates every model on a dataset:

```bash
python run.py --config configs/agnews_title.yaml
```

Models (defined in `src/config.py`, `DEFAULT_MODELS`): majority baseline, Multinomial Naive Bayes,
Logistic Regression, class-conditional n-gram LMs (unigram add-k, bigram and trigram Kneser-Ney),
and a fastText-style neural net. All share one interface (`src/models/base.py`) and see identical tokens.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU build
pip install -r requirements.txt
```

Smoke test (synthetic data, about 15 seconds):

```bash
python scripts/make_toy_data.py
python run.py --config configs/toy.yaml
```

The toy text is random words from class-specific pools, so its scores mean nothing. Word order is
random too, which is why the bigram/trigram LMs lose there; that won't hold on real text.

## Data (download yourself, put here)

| Dataset | Path | Notes |
| --- | --- | --- |
| AG News | `data/raw/ag_news/train.csv`, `test.csv` | Original CSV release with separate **title** and **description** columns (labels 1-4; with or without a header row). The common HF `ag_news` release merges them into one `text` field and won't work for RQ1. Alternatively set `data.hf_name` to an HF copy that keeps a `title` column. |
| Fake and Real News | `data/raw/fake_real/Fake.csv`, `True.csv` | Kaggle (Bisaillon). Columns: title, text, subject, date. |
| BABE | `data/raw/babe/final_labels_SG2.xlsx` (or a .csv) | Needs `text`, a label column (`label_bias` / `label`) and ideally `biased_words`, `outlet`, `type`, `news_link`. |

## Configs

| Config | Phase / condition |
| --- | --- |
| `agnews_title`, `agnews_desc`, `agnews_full` | Phase 1, conditions A/B/C |
| `fakereal_raw_title`, `fakereal_raw_text`, `fakereal_clean_title`, `fakereal_clean_text` | Phase 2 |
| `babe` | Phase 3 (also reports full-data 5-fold CV) |
| `toy` | Smoke test |

Any key in `src/config.py: DEFAULTS` can be overridden in a YAML. Useful ones:

- `data.train_fraction: 0.05` builds learning curves (Phase 4)
- `features.ngram_range: [1, 3]` runs the n-gram-range ablation
- `preprocess.keep_punct: ["!", "?"]` keeps punctuation tokens (fake-news style)
- `preprocess.remove_stopwords: true`
- `tune.subsample` sets how many training docs CV tuning uses (default 20,000; the final model is refit on all)
- a `models:` block replaces the model list (copy entries from `DEFAULT_MODELS`)

Flags: `--models naive_bayes,logreg` runs a subset; `--limit 2000` does a quick run on a sample.

## Outputs: `results/<experiment>/`

- `summary.csv` / `summary.md`: one row per model with accuracy, macro P/R/F1, a bootstrap 95% CI on macro-F1, and train/predict time
- `mcnemar.csv`: pairwise McNemar tests between models
- `data_stats.json`: split sizes, class balance, average length
- `<model>/metrics.json`: per-class metrics, chosen hyperparameters, full tuning table, NN training history
- `<model>/confusion.png` and `.csv`
- `<model>/top_features.csv`:
  - NB: log-probability ratio
  - LR: coefficients
  - LMs: n-gram log ratio
  - NN: the word's logit contribution W_c·e_w
- `<model>/errors.csv`: the 20 most confident wrong predictions
- `<model>/predictions.csv`: per-example predictions, used for Phase 4

`results/LOG.md` gets one line per model run.

## Guarantees built in

- **Leakage-safe features.** Vectorisers, vocabularies and `<unk>` thresholds are fit inside every `fit()`, so CV folds never see held-out text.
- **Shared splits.** Datasets without an official split are de-duplicated *before* a stratified 80/20 split. The split is saved to `data/processed/<dataset>_split.csv` and reused by every condition and model. Delete that file to re-split.
- **Test set untouched during tuning.** Tuning uses CV on training data, or the NN's internal validation split.
- **Fake/Real.** `subject` and `date` are never model inputs. `clean: true` strips Reuters datelines, image credits, URLs and handles (`src/load.py: scrub_fake_real`).
- **BABE.** Rows labelled "No agreement" are dropped and counted. `biased_lexicon_precision_at_50` is the share of the top-50 "biased" features found in the training-set annotated lexicon.
- **Valid n-gram LMs.** Kneser-Ney and add-k conditional distributions are checked to sum to 1, and unseen words map to `<unk>`, so there is never a log 0.

## Layout

```
run.py                 entry point
src/config.py          defaults + YAML merge, seeding
src/load.py            dataset loaders, cleaning, de-dup, saved splits
src/preprocess.py      tokenisation shared by all models
src/features.py        TF-IDF / count vectorisers
src/models/            baseline, nb, logreg, ngram_lm, fasttext_nn
src/tune.py            CV / validation tuning
src/evaluate.py        metrics, bootstrap CIs, McNemar, confusion plots
src/analyze.py         errors, predictions, lexicon overlap
configs/               one YAML per experiment
scripts/make_toy_data.py
```
