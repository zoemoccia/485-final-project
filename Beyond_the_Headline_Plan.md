# Beyond the Headline — Detailed Implementation & Writing Plan

November 29, 2026

## Overview and model suite

The project trains the same five model families on AG News, Fake and Real News, and BABE, then compares them in a final phase to answer the main question: do simple NLP models understand news content, or do they lean on surface patterns?

Every dataset phase reuses one shared codebase (Phase 0), so each dataset phase is mostly configuration plus dataset-specific analysis.

| # | Model | Input | Why it's in the study |
| --- | --- | --- | --- |
| 0 | Majority-class baseline | none | Floor every model must beat (proposal requirement) |
| 1 | Multinomial Naive Bayes | TF-IDF or raw counts, unigram + bigram | Fast generative baseline; log-probability ratios give interpretable features |
| 2 | N-gram language-model classifiers (unigram, bigram, trigram) | Token sequences | One smoothed LM per class; predicts the class whose LM gives the text the highest probability. Shows how much word *order* adds over bag-of-words |
| 3 | Simple neural net (fastText-style) | Word + bigram embeddings, averaged | Trains in minutes on CPU; the "learned representation" comparison point |
| 4 | Logistic Regression | TF-IDF, unigram + bigram | Kept from the proposal; its coefficients are the main feature-analysis tool |

Assumption: "a few n-gram models" means class-conditional n-gram language models (n = 1, 2, 3). If you meant Naive Bayes / Logistic Regression with different n-gram feature ranges instead, that is covered too as an ablation in each phase.

How the phases map to the research questions:

- **Phase 1 – AG News** answers RQ1 (headline vs. headline + description).
- **Phase 2 – Fake and Real News** answers RQ2 (real vs. fake, and which words drive it).
- **Phase 3 – BABE** answers RQ3 (biased language and which features signal it).
- **Phase 4 – Comparison** answers the main question across all three.

## Phase 0 – Shared setup (do this first, about 2–3 days)

Build the pipeline once so each dataset phase only swaps a config file. Goal: one command, `python run.py --config configs/agnews_title.yaml`, trains every model and writes metrics, confusion matrices, and top features to `results/<experiment>/`.

### Repo layout

```
project/
  data/raw/            # downloaded files, never edited
  data/processed/      # cleaned, de-duplicated, split parquet/CSV
  src/
    load.py            # one loader per dataset -> DataFrame(text, label, extra cols)
    preprocess.py      # clean + tokenize
    features.py        # TF-IDF / count vectorizers
    models/
      baseline.py  nb.py  logreg.py  ngram_lm.py  fasttext_nn.py
    evaluate.py        # metrics, confusion matrix, bootstrap CIs, McNemar
    analyze.py         # top features, error samples
  configs/             # one YAML per experiment
  results/             # metrics.json, confusion.png, top_features.csv per run
  notebooks/           # exploration and figures only, no core logic
  run.py
```

### Steps

1. **Environment.** Python 3.11, `scikit-learn`, `pandas`, `numpy`, `nltk` (or `spacy`), `datasets` (Hugging Face), `torch` (CPU is fine), `matplotlib`, `pyyaml`. Pin versions in `requirements.txt`. Set one global random seed (e.g. 42) and pass it everywhere.
2. **Preprocessing (`preprocess.py`).** Lowercase, tokenize (NLTK `word_tokenize` or spaCy), strip punctuation and extra whitespace, optionally replace numbers with `<num>`. Keep a flag to *not* remove stopwords: for bias and fake news, words like "so-called" or "just" carry signal. Return token lists so the n-gram LMs and the NN can share them.
3. **Splits.** Use AG News' official split. For the other two: de-duplicate (exact text match, then lowercase/whitespace-normalized match), then a stratified 80/20 train/test split with the fixed seed. Save split IDs to disk so every model sees identical data.
4. **Features (`features.py`).** `TfidfVectorizer(ngram_range=(1,2), min_df=2 to 5, sublinear_tf=True)`. Also a `CountVectorizer` variant, since Multinomial NB often does better on raw counts. Fit on training data only.
5. **Models.** Each model gets the same interface: `fit(train_texts, train_labels)`, `predict(texts)`, `top_features(k)`.
   - *Baseline:* `DummyClassifier(strategy="most_frequent")`.
   - *Naive Bayes:* `MultinomialNB`; tune `alpha` over {0.01, 0.1, 0.5, 1.0}.
   - *Logistic Regression:* `LogisticRegression(max_iter=2000)`; tune `C` over {0.1, 1, 10}; use `class_weight="balanced"` if classes are skewed.
   - *N-gram LMs:* write your own (good for the report) or use `nltk.lm`. Train one LM per class for n = 1, 2, 3, with `<s>`/`</s>` padding and an `<unk>` token for words seen fewer than 2 times. Smooth with add-k (tune k over {0.01, 0.1, 1}) and, if time allows, interpolated Kneser-Ney. Predict with argmax over classes of log P(class) + sum of log P(w\_i | context). Sum log probabilities, never multiply raw probabilities.
   - *Simple NN:* PyTorch `nn.EmbeddingBag(vocab, 64, mode="mean")` then `nn.Linear(64, n_classes)`; add hashed bigrams for the fastText trick. Adam, lr 1e-3 to 5e-3, 5–10 epochs, early stopping on a validation split carved from train. Fallback if PyTorch is a hassle: `sklearn.neural_network.MLPClassifier(hidden_layer_sizes=(128,))` on TF-IDF.
6. **Tuning.** 5-fold stratified CV on training data only (`GridSearchCV` for sklearn models; a manual loop for the LMs and NN). Touch the test set once per final model.
7. **Evaluation (`evaluate.py`).** Accuracy, per-class and macro precision / recall / F1, confusion matrix plot, training time, and prediction time. Add 1,000-sample bootstrap 95% CIs on macro-F1 and McNemar's test between the best two models. Write everything to `metrics.json`.
8. **Feature analysis (`analyze.py`).** Top 20 LR coefficients per class, top 20 NB log-probability ratios per class, and the 20 most confident wrong predictions with their text, for qualitative error analysis.

**Done when:** a toy run on 2,000 AG News examples produces a results folder for all five models.

## Phase 1 – AG News: headline vs. full text (RQ1, progress report)

Phase 1 measures how much accuracy the description adds over the headline alone, for every model. It is the progress-report deliverable.

### Data

1. **Get a version with separate title and description columns.** The common Hugging Face `ag_news` release stores one combined `text` field. That can't support RQ1 cleanly. Use the original CSV release (columns: class index, title, description; 120,000 train / 7,600 test), mirrored on Kaggle and elsewhere. Check the column names before writing the loader.
2. Map labels to 0–3 (World, Sports, Business, Sci/Tech). Confirm classes are balanced (they should be about 30,000 per class in train).
3. Clean HTML entities and leftover markup (`&lt;`, `#39;`, `\\`) that appear in the descriptions.
4. Hold out 10% of train as a validation set for NN early stopping only.

### Experiments

Run every model in each of three input conditions:

| Condition | Input text | Purpose |
| --- | --- | --- |
| A | Title only | RQ1 short-text condition |
| B | Description only | Separates "more text" from "different text" |
| C | Title + description | RQ1 full-text condition |

That is 5 models × 3 conditions = 15 runs. Extra ablations if time allows:

- **N-gram range:** NB and LR with (1,1), (1,2), (1,3) features. This makes a nice contrast with the n-gram LM results.
- **Learning curve:** train on 1%, 5%, 25%, 100% of the training set in condition C, for all models. Reused in Phase 4.
- **Source-tag check:** many descriptions contain tags like "(Reuters)" or "AP -". Re-run condition C with those removed to see whether they act as shortcuts.

### Analysis

- Plot accuracy and macro-F1 for A vs. C per model. Report the gap in percentage points, with bootstrap CIs.
- Confusion matrices for the best model in A and in C. Expect Business ↔ Sci/Tech to be the main confusion; check whether description text reduces it.
- Top 20 features per class (LR and NB). Look for topic words ("Iraq", "Yankees") versus outlet artifacts ("Reuters", "AFP").
- 20 headline-only errors that the full-text model gets right: what made the headline ambiguous?

### Deliverables

- [ ] Results table: 5 models × 3 conditions × (accuracy, macro-F1)
- [ ] Bar chart of title-only vs. full-text accuracy per model
- [ ] Two confusion matrices and a top-features table
- [ ] One paragraph answering RQ1 with numbers

## Phase 2 – Fake and Real News: real vs. fake (RQ2)

Phase 2 is where shortcut learning is most likely, so the main result is not the raw accuracy. It is how much accuracy survives once obvious source artifacts are removed. Expect models to score near 99% on raw data; that number alone answers nothing.

### Data

1. Load `Fake.csv` and `True.csv`. Label fake = 1, real = 0. Columns: title, text, subject, date.
2. Drop rows with empty or whitespace-only `text`. Many fake rows have this.
3. De-duplicate on normalized `text`, then on normalized `title`, *before* splitting. Otherwise copies land in both train and test.
4. **Leakage scrub.** Build a "clean" version alongside the "raw" one:
   - Strip the dateline prefix on real articles, e.g. `WASHINGTON (Reuters) -`. Use a regex for `^.{0,80}?\(Reuters\)\s*-\s*`.
   - Remove the words "Reuters", "21st Century Wire", image-credit lines ("Featured image via …"), Twitter handles, and URLs.
   - Never use `subject` or `date` as features. Subject values don't overlap between the two files, so they give the label away.
5. Stratified 80/20 split, then 10% of train for NN validation.

### Experiments

| Condition | Input | Purpose |
| --- | --- | --- |
| Raw-title | Title, uncleaned | Headline-only baseline |
| Raw-text | Body, uncleaned | Shows the shortcut ceiling |
| Clean-title | Title, scrubbed | Main RQ2 headline result |
| Clean-text | Body, scrubbed | Main RQ2 full-text result |

Run all 5 models in each condition (20 runs). Raw-minus-clean accuracy is a key number for the report.

Extra experiments:

- **Stylistic features (PCoT-inspired).** Compute per-article: share of ALL-CAPS words, exclamation and question marks per 100 tokens, average sentence length, first/second-person pronoun rate, and counts from a small persuasion/emotion lexicon you write (e.g. "shocking", "destroy", "must see"). Train LR on these features alone, then on TF-IDF + these. If style alone gets high accuracy, that supports the "surface patterns" story.
- **Topic control.** Restrict both classes to political articles only and re-run, to check that the model isn't just separating politics from world news.

### Analysis

- Top 30 LR coefficients and NB log-ratios for fake and real, raw vs. clean. Show which artifact words drop out after cleaning and what replaces them.
- Error analysis on 20 false positives and 20 false negatives from the clean-text best model.
- **Optional human annotation (from the proposal):** sample 200–300 clean headlines, have two teammates label real/fake independently, compute Cohen's kappa (`sklearn.metrics.cohen_kappa_score`), and compare human accuracy to the models on the same headlines. This gives a human reference point.

### Deliverables

- [ ] 5 models × 4 conditions results table
- [ ] Raw vs. clean accuracy chart (the headline figure for RQ2)
- [ ] Top-feature tables, raw vs. clean
- [ ] Stylistic-feature result and, if done, the kappa and human-vs-model comparison

## Phase 3 – BABE: biased vs. unbiased sentences (RQ3)

Phase 3 is the hardest task and the smallest dataset (about 3,700 sentences), so expect much lower scores than Phases 1–2. The distinctive analysis here: BABE's expert-marked biased words let you check whether the models' top features match what humans flagged.

### Data

1. Load the BABE release (Hugging Face or the authors' GitHub). Expected columns: `text`, `outlet`, `topic`, `type` (left / center / right), `label_bias`, `label_opinion`, `biased_words`. Check the actual names.
2. Keep only "Biased" and "Non-biased" rows. Drop "No agreement" rows and report how many you dropped.
3. Parse `biased_words` into a list per sentence; save it for the analysis step.
4. De-duplicate, then a stratified 80/20 split. Because the data is small, **also report 5-fold stratified CV mean ± std** on the full de-duplicated set. A single 740-sentence test set gives noisy numbers.
5. If the data has an article ID or link, consider a grouped split (`GroupShuffleSplit`) so sentences from the same article don't land in both train and test.

### Model adjustments for small data

- Lower `min_df` to 1–2; vocabulary will be small.
- N-gram LMs: trigram will be very sparse. Expect unigram/bigram to win; that is itself a finding. Report it rather than hide it.
- NN: smaller embedding (32), heavier dropout, more epochs with early stopping. Optional: initialize with pretrained GloVe 100-d vectors, the one change most likely to help on 3,700 examples.
- Use `class_weight="balanced"` for LR if labels are skewed; check the class ratio first.

### Experiments

1. All 5 models on sentence text (main RQ3 result).
2. **Lexicon baseline:** predict "biased" if a sentence contains any word from the training-set `biased_words` lexicon. A strong lexicon baseline would show bias here is mostly lexical.
3. **Breakdowns:** best model's F1 by outlet leaning (left / center / right) and by topic. Do some outlets or topics get flagged as biased more often regardless of content?
4. Optional: second task predicting `label_opinion` (fact / opinion / mixed) with the same pipeline, to compare opinion vs. bias detection.

### Analysis

- **Feature-to-annotation overlap:** take the top 50 "biased" features from LR and NB, and compute what fraction appear in the annotated `biased_words` lexicon (precision@50). This ties model features to the lexical-bias idea in the NAACL 2024 paper.
- Top features for the unbiased class too; check whether they are neutral reporting verbs ("said", "according").
- Error analysis: 20 biased sentences the model misses. Are they informational bias (what's included) rather than lexical bias (word choice)? Bag-of-words models should struggle with the former.

### Deliverables

- [ ] Results table: 5 models + lexicon baseline, test-set and CV scores
- [ ] Precision@50 overlap table (LR, NB)
- [ ] F1 by outlet leaning chart
- [ ] Short qualitative error analysis

## Phase 4 – Cross-dataset comparison (main research question)

Phase 4 writes no new models. It runs a few cross-cutting tests on Phases 1–3 to judge whether high accuracy reflects content understanding or surface patterns.

### Steps

1. **Master results table.** One script reads every `metrics.json` and builds a models × datasets table of macro-F1 with 95% CIs, plus the margin over the majority baseline. Use each dataset's main condition: AG News title+description, Fake/Real clean-text, BABE sentences.
2. **Model-family ranking.** For each dataset, rank the five models and run McNemar's test between adjacent pairs. Question to answer: does the ranking stay the same across tasks, or does the NN only win where there is lots of data?
3. **Learning curves.** Train every model on 1%, 5%, 25%, 100% of each training set (BABE: 10%, 25%, 50%, 100%). Plot macro-F1 vs. training size per dataset. Expect NB to lead at small sizes and the NN or LR to overtake at large sizes.
4. **Word-order test.** Compare unigram LM vs. bigram/trigram LM, and NB/LR with (1,1) vs. (1,2) features, on all three datasets. If order adds little everywhere, models mostly use word presence.
5. **Feature-masking (shortcut) test.** For each dataset, delete the top-k LR features (k = 10, 50, 100) from the *test* texts and measure the accuracy drop for every model. A steep drop from a few words means reliance on a narrow set of cues.
6. **Efficiency.** Training time and prediction time per model per dataset. Useful for the "simple/fast" discussion.
7. **Synthesis.** For each dataset, write one row: best model, margin over baseline, raw-vs-clean or masking drop, and whether the top features look like content, artifacts, or style.

### Deliverables

- [ ] Master results table (the main table of the final report)
- [ ] Learning-curve figure, one panel per dataset
- [ ] Feature-masking figure
- [ ] Synthesis table + 2–3 paragraph answer to the main question

## Writing plan

The progress report covers Phase 0 + Phase 1. The final report covers everything, with Phase 4 as its centerpiece. Draft each section as soon as its phase finishes, not at the end.

### Final report outline

| Section | Content | Written after | Rough length |
| --- | --- | --- | --- |
| 1. Introduction | Motivation, main RQ + 3 sub-RQs, one-sentence summary of findings | Phase 4 (revise) | 0.5 page |
| 2. Related work | PCoT (ACL 2025), media-bias LLM study (NAACL 2024), and 1–2 papers on shortcut learning / dataset artifacts | Phase 0 | 0.5–1 page |
| 3. Datasets | One paragraph + stats table per dataset: size, class balance, avg length, cleaning, de-dup counts, splits | Phases 1–3 | 1 page |
| 4. Methods | Preprocessing, features, the five models (one paragraph each, with the n-gram LM scoring formula), tuning, metrics, significance tests | Phase 0 | 1–1.5 pages |
| 5. Experiments and results | One subsection per dataset: results table, key figure, feature analysis, short error analysis | Phases 1–3 | 3 pages |
| 6. Cross-dataset analysis | Master table, learning curves, masking test, synthesis table | Phase 4 | 1.5 pages |
| 7. Discussion | Answer to the main question; what "high accuracy" means for each task; limitations | Phase 4 | 1 page |
| 8. Conclusion and future work | Transformers, human annotation at scale, cross-dataset transfer | Phase 4 | 0.25 page |

### Figures and tables to plan for

1. Dataset statistics table (Section 3)
2. AG News: title-only vs. full-text bar chart + confusion matrix
3. Fake/Real: raw vs. clean accuracy chart + top-features table
4. BABE: precision@50 overlap table + F1 by outlet leaning
5. Master results table (the paper's main table)
6. Learning curves, one panel per dataset
7. Feature-masking curves

### Writing tips

- Lead each results subsection with the answer and its number ("Adding descriptions raised LR accuracy from X% to Y%"), then the supporting detail.
- Report macro-F1 as the headline metric; accuracy can hide poor minority-class performance, especially on BABE.
- Put the leakage scrub and the dropped "No agreement" rows in the Datasets section. Reviewers will look for them.
- Keep a running `results/LOG.md`: date, experiment, config, headline number. It makes the write-up much faster.

## Schedule, division of work, and pitfalls

Phase 0 blocks everything; after it, Phases 2 and 3 can run in parallel with Phase 1 if you split the team. Due dates aren't in the proposal, so the schedule below uses relative days. Fill in real dates.

### Suggested order

1. **Days 1–3:** Phase 0 shared pipeline (whole team; one person owns `models/`, one owns `evaluate.py` + `analyze.py`, one owns loaders).
2. **Days 3–6:** Phase 1 AG News, then write the progress report.
3. **Days 5–10, in parallel:** Phase 2 (one person) and Phase 3 (one person). Optional human annotation runs alongside Phase 2.
4. **Days 10–12:** Phase 4 comparison runs and figures.
5. **Days 12–15:** Final report: Sections 6–7, then revise the introduction and abstract last.

### Open questions

- Progress-report and final-report due dates?
- How many teammates, and who owns which phase?
- Is Logistic Regression staying alongside the new models, or being replaced? (This plan keeps it, since it is the main feature-analysis tool.)

### Pitfalls checklist

- [ ] Vectorizers, vocabularies, the BABE lexicon, and `<unk>` thresholds fit on training data only
- [ ] De-duplication done before splitting (Fake/Real and BABE)
- [ ] Test set evaluated once per final model; all tuning via CV or the validation split
- [ ] `subject` and `date` never used as Fake/Real features; Reuters datelines removed in the clean condition
- [ ] N-gram LMs sum log probabilities and handle unseen words (no log 0)
- [ ] Same seed and same split files for every model
- [ ] Macro-F1 reported, not only accuracy
- [ ] Every headline number has a CI or CV std next to it
