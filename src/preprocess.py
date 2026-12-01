"""Text cleaning and tokenisation shared by every model.

Output is a list of token lists so the TF-IDF models, the n-gram LMs and the NN all see
identical tokens.
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD = r"[a-z0-9]+(?:['\-][a-z0-9]+)*"   # keeps "don't", "so-called"
_NUM = re.compile(r"^\d+([.,]\d+)*(st|nd|rd|th|s|m|bn|k)?$")


def make_tokenizer(cfg: dict):
    p = cfg["preprocess"]
    keep = "".join(re.escape(c) for c in p.get("keep_punct", []))
    pattern = re.compile(_WORD + (f"|[{keep}]" if keep else ""))
    stop = ENGLISH_STOP_WORDS if p.get("remove_stopwords") else frozenset()

    if p.get("tokenizer") == "nltk":
        from nltk.tokenize import word_tokenize   # needs nltk.download("punkt_tab") once
        keep_set = set(p.get("keep_punct", []))

        def base(s):
            return [t for t in word_tokenize(s) if re.fullmatch(_WORD, t) or t in keep_set]
    else:
        def base(s):
            return pattern.findall(s)

    def tokenize(text: str) -> list[str]:
        s = str(text)
        if p.get("lowercase", True):
            s = s.lower()
        toks = base(s)
        if p.get("replace_numbers", True):
            toks = ["<num>" if _NUM.match(t) else t for t in toks]
        if stop:
            toks = [t for t in toks if t not in stop]
        return toks

    return tokenize


def tokenize_all(texts, cfg: dict) -> list[list[str]]:
    tok = make_tokenizer(cfg)
    return [tok(t) for t in texts]
