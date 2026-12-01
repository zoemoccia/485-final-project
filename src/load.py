"""Dataset loaders.

Each loader returns (train_df, test_df, label_names). Both frames have at least
`text` and `label` (int) columns, plus any dataset-specific extras (outlet, topic, ...).

Expected raw file locations (download them yourself; see README):
  data/raw/ag_news/train.csv, test.csv      original AG News CSVs (class, title, description)
  data/raw/fake_real/Fake.csv, True.csv     Kaggle "Fake and Real News"
  data/raw/babe/<file>.xlsx or .csv         BABE (e.g. final_labels_SG2.xlsx)
"""
from __future__ import annotations

import ast
import html
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

RAW = "data/raw"
PROCESSED = "data/processed"


# ---------------------------------------------------------------- helpers
def _norm(s: str) -> str:
    """Normalisation used only for de-duplication."""
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def dedupe(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Drop duplicates on each column in turn (normalised). Returns frame + counts dropped."""
    dropped = {}
    for c in cols:
        before = len(df)
        key = df[c].map(_norm)
        df = df[~key.duplicated(keep="first")]
        dropped[c] = before - len(df)
    return df.reset_index(drop=True), dropped


def split_once(df: pd.DataFrame, name: str, test_size: float, seed: int,
               group_col: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split, saved to data/processed/<name>_split.csv so every
    experiment and model on this dataset sees exactly the same rows."""
    os.makedirs(PROCESSED, exist_ok=True)
    path = os.path.join(PROCESSED, f"{name}_split.csv")
    df = df.copy()
    df["row_id"] = np.arange(len(df))
    if os.path.exists(path):
        saved = pd.read_csv(path)
        if len(saved) == len(df):
            df = df.merge(saved[["row_id", "split"]], on="row_id")
            return (df[df.split == "train"].drop(columns="split").reset_index(drop=True),
                    df[df.split == "test"].drop(columns="split").reset_index(drop=True))
        print(f"[load] {path} does not match current data ({len(saved)} vs {len(df)} rows); re-splitting")
    if group_col and group_col in df.columns:
        n_splits = max(2, round(1 / test_size))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        _, test_idx = next(sgkf.split(df, df["label"], groups=df[group_col].fillna("NA")))
        is_test = np.zeros(len(df), bool)
        is_test[test_idx] = True
    else:
        _, test_idx = train_test_split(np.arange(len(df)), test_size=test_size,
                                       stratify=df["label"], random_state=seed)
        is_test = np.zeros(len(df), bool)
        is_test[test_idx] = True
    df["split"] = np.where(is_test, "test", "train")
    df[["row_id", "split"]].to_csv(path, index=False)
    return (df[~is_test].drop(columns="split").reset_index(drop=True),
            df[is_test].drop(columns="split").reset_index(drop=True))


def _combine(df: pd.DataFrame, choice: str, fields: dict[str, list[str]]) -> pd.Series:
    if choice not in fields:
        raise ValueError(f"data.input must be one of {list(fields)}, got {choice!r}")
    return df[fields[choice]].fillna("").astype(str).agg(" . ".join, axis=1)


# ---------------------------------------------------------------- AG News
AG_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def clean_ag(s: str) -> str:
    s = html.unescape(str(s))
    s = re.sub(r"#(\d+);", lambda m: chr(int(m.group(1))), s)        # "#39;" -> "'"
    s = re.sub(r"&lt;.*?&gt;|<[^>]+>", " ", s)                        # leftover tags
    s = s.replace("\\", " ").replace("quot;", '"')
    return re.sub(r"\s+", " ", s).strip()


def _read_ag_csv(path: str) -> pd.DataFrame:
    first = pd.read_csv(path, nrows=1, header=None)
    has_header = not str(first.iloc[0, 0]).strip().isdigit()
    df = pd.read_csv(path, header=0 if has_header else None)
    df = df.iloc[:, :3]
    df.columns = ["label", "title", "description"]
    return df


def _strip_source_tags(s: str) -> str:
    """Remove outlet tags such as '(Reuters)', 'AP -', 'AFP -' (Phase 1 source-tag check)."""
    s = re.sub(r"\((Reuters|AP|AFP|Canadian Press|SPACE\.com|Forbes\.com)\)", " ", s, flags=re.I)
    s = re.sub(r"^\s*(Reuters|AP|AFP)\s*-\s*", " ", s)
    s = re.sub(r"\b(Reuters|AFP)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_ag_news(cfg: dict):
    d = cfg["data"]
    tr_p, te_p = os.path.join(RAW, "ag_news", "train.csv"), os.path.join(RAW, "ag_news", "test.csv")
    if os.path.exists(tr_p):
        train, test = _read_ag_csv(tr_p), _read_ag_csv(te_p)
    elif d.get("hf_name"):
        from datasets import load_dataset
        ds = load_dataset(d["hf_name"])
        train, test = ds["train"].to_pandas(), ds["test"].to_pandas()
        if "title" not in train.columns:
            raise ValueError(f"{d['hf_name']} has no separate title column; RQ1 needs one. "
                             "Use the original CSV release instead (see README).")
    else:
        raise FileNotFoundError(f"Put AG News CSVs at {tr_p} and {te_p}, or set data.hf_name.")
    for df in (train, test):
        if df["label"].min() == 1:                    # original CSV uses 1..4
            df["label"] = df["label"] - 1
        df["label"] = df["label"].astype(int)
        for c in ("title", "description"):
            df[c] = df[c].map(clean_ag)
            if d.get("strip_source_tags"):
                df[c] = df[c].map(_strip_source_tags)
    fields = {"title": ["title"], "description": ["description"],
              "title_description": ["title", "description"]}
    for df in (train, test):
        df["text"] = _combine(df, d["input"], fields)
    return train, test, AG_LABELS


# ---------------------------------------------------------------- Fake and Real News
FAKE_LABELS = ["real", "fake"]

_DATELINE = re.compile(r"^\s*[^()\n]{0,80}?\((Reuters)\)\s*[-–—]\s*")
_SCRUB = [
    re.compile(r"\(?\bReuters\b\)?", re.I),
    re.compile(r"21st Century Wire", re.I),
    re.compile(r"Featured image (via|by|credit)[^\n]*", re.I),
    re.compile(r"(Photo|Image) (by|via|credit)[^\n.]*", re.I),
    re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+|bit\.ly/\S+"),
    re.compile(r"@\w+"),
]
_MEDIA_TAGS = re.compile(r"[\[(]\s*(video|videos|image|images|tweet|tweets|watch)\s*[\])]|\bWATCH:\s*", re.I)


def scrub_fake_real(s: str, media_tags: bool = False) -> str:
    """Remove source artifacts that give the label away (Phase 2 'clean' condition)."""
    s = _DATELINE.sub(" ", str(s))
    for pat in _SCRUB:
        s = pat.sub(" ", s)
    if media_tags:
        s = _MEDIA_TAGS.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_fake_real(cfg: dict):
    d = cfg["data"]
    base = os.path.join(RAW, "fake_real")
    fake = pd.read_csv(os.path.join(base, "Fake.csv"))
    real = pd.read_csv(os.path.join(base, "True.csv"))
    fake["label"], real["label"] = 1, 0
    df = pd.concat([real, fake], ignore_index=True)
    n0 = len(df)
    df = df[df["text"].fillna("").str.strip().str.len() > 0]
    n_empty = n0 - len(df)
    # De-duplicate on the dataset, not the experiment's input, so all conditions share one split.
    df, dropped = dedupe(df, ["text", "title"])
    print(f"[load] fake_real: dropped {n_empty} empty-text rows, duplicates {dropped}; {len(df)} remain")
    train, test = split_once(df, "fake_real", d["test_size"], cfg["seed"])
    fields = {"title": ["title"], "text": ["text"], "title_text": ["title", "text"]}
    for part in (train, test):
        if d.get("clean"):
            for c in ("title", "text"):
                part[c] = part[c].map(lambda s: scrub_fake_real(s, d.get("scrub_media_tags", False)))
        part["text_in"] = _combine(part, d["input"], fields)
    # `subject` and `date` are kept for inspection only; they are never model inputs.
    train, test = (p.rename(columns={"text": "body"}).rename(columns={"text_in": "text"}) for p in (train, test))
    return train, test, FAKE_LABELS


# ---------------------------------------------------------------- BABE
BABE_LABELS = ["non-biased", "biased"]


def _parse_words(v) -> list[str]:
    if isinstance(v, list):
        return v
    if pd.isna(v) or str(v).strip() in ("", "[]"):
        return []
    try:
        out = ast.literal_eval(str(v))
        return [str(w) for w in out] if isinstance(out, (list, tuple)) else [str(out)]
    except (ValueError, SyntaxError):
        return [w.strip() for w in re.split(r"[;,]", str(v)) if w.strip()]


def load_babe(cfg: dict):
    d = cfg["data"]
    base = os.path.join(RAW, "babe")
    files = sorted(f for f in os.listdir(base) if f.endswith((".xlsx", ".csv"))) if os.path.isdir(base) else []
    if d.get("file"):
        files = [d["file"]]
    if files:
        p = os.path.join(base, files[0])
        df = pd.read_excel(p) if p.endswith(".xlsx") else pd.read_csv(p, sep=d.get("sep", None), engine="python")
    elif d.get("hf_name"):
        from datasets import load_dataset
        ds = load_dataset(d["hf_name"])
        df = pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)
    else:
        raise FileNotFoundError(f"Put the BABE file in {base}/ or set data.hf_name.")
    df.columns = [c.strip().lower() for c in df.columns]
    label_col = next((c for c in ("label_bias", "label", "bias") if c in df.columns), None)
    if label_col is None:
        raise ValueError(f"No bias label column found in {list(df.columns)}")
    raw = df[label_col].astype(str).str.strip().str.lower()
    mapping = {"biased": 1, "non-biased": 0, "not biased": 0, "unbiased": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    df["label"] = raw.map(mapping)
    n_drop = int(df["label"].isna().sum())
    print(f"[load] babe: dropping {n_drop} rows without a biased/non-biased label "
          f"(values: {sorted(raw[df['label'].isna()].unique())[:5]})")
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["biased_words"] = df.get("biased_words", pd.Series([[]] * len(df), index=df.index)).map(_parse_words)
    df, dropped = dedupe(df, ["text"])
    print(f"[load] babe: duplicates dropped {dropped}; {len(df)} sentences remain")
    group = "news_link" if d.get("group_split") else None
    train, test = split_once(df, "babe", d["test_size"], cfg["seed"], group_col=group)
    return train, test, BABE_LABELS


# ---------------------------------------------------------------- generic CSV (toy / custom)
def load_csv(cfg: dict):
    """Generic loader: data.path -> CSV with `label` plus text field(s).
    data.fields maps input choices to column lists, e.g. {title: [title], full: [title, description]}."""
    d = cfg["data"]
    df = pd.read_csv(d["path"])
    names = d.get("label_names") or sorted(df["label"].unique().tolist())
    if not pd.api.types.is_numeric_dtype(df["label"]):
        df["label"] = df["label"].map({n: i for i, n in enumerate(names)})
    fields = d.get("fields") or {"text": ["text"]}
    df, _ = dedupe(df, [fields[d["input"]][-1]])
    name = os.path.splitext(os.path.basename(d["path"]))[0]
    train, test = split_once(df, name, d["test_size"], cfg["seed"])
    for part in (train, test):
        part["text"] = _combine(part, d["input"], fields)
    return train, test, [str(n) for n in names]


LOADERS = {"ag_news": load_ag_news, "fake_real": load_fake_real, "babe": load_babe, "csv": load_csv}


def load(cfg: dict):
    d = cfg["data"]
    train, test, labels = LOADERS[d["dataset"]](cfg)
    rng = np.random.RandomState(cfg["seed"])
    if d.get("train_fraction", 1.0) < 1.0:
        train, _ = train_test_split(train, train_size=d["train_fraction"], stratify=train["label"],
                                    random_state=cfg["seed"])
        train = train.reset_index(drop=True)
    if d.get("limit"):
        n = int(d["limit"])
        if len(train) > n:
            train = train.iloc[rng.permutation(len(train))[:n]].reset_index(drop=True)
        n_test = max(1, n // 4)
        if len(test) > n_test:
            test = test.iloc[rng.permutation(len(test))[:n_test]].reset_index(drop=True)
    return train, test, labels
