"""Class-conditional n-gram language-model classifier.

One n-gram LM is trained per class. A document is assigned to

    argmax_c  log P(c) + sum_i log P_c(w_i | w_{i-n+1} ... w_{i-1})

Smoothing:
  add_k  P(w|h) = (c(h,w) + k) / (c(h) + k|V|)
  kn     interpolated Kneser-Ney with absolute discount d; lower orders use
         continuation counts, the unigram level interpolates with uniform 1/|V|
         so unseen words never get probability 0.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .base import TextClassifier, one_vs_rest_ratio, top_from_matrix

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


class NgramLM:
    def __init__(self, n: int, V: int, smoothing: str = "kn", k: float = 0.1, d: float = 0.75):
        self.n, self.V, self.smoothing, self.k, self.d = n, V, smoothing, k, d

    def _targets(self, doc):
        padded = [BOS] * (self.n - 1) + list(doc) + [EOS]
        for i in range(self.n - 1, len(padded)):
            yield tuple(padded[i - self.n + 1: i + 1])

    def fit(self, docs):
        n = self.n
        raw = {o: Counter() for o in range(1, n + 1)}
        for doc in docs:
            for gram in self._targets(doc):
                for o in range(1, n + 1):
                    raw[o][gram[n - o:]] += 1
        self.raw = raw
        # Tables used at each order: raw counts at the top, continuation counts below (KN only).
        tables = {n: raw[n]}
        for o in range(n - 1, 0, -1):
            if self.smoothing == "kn":
                cont = Counter()
                for g in raw[o + 1]:
                    cont[g[1:]] += 1              # number of distinct left-extensions
                tables[o] = cont
            else:
                tables[o] = raw[o]
        self.tables = tables
        self.ctx_total, self.ctx_types = {}, {}
        for o in range(1, n + 1):
            tot, typ = defaultdict(int), defaultdict(int)
            for g, c in tables[o].items():
                tot[g[:-1]] += c
                typ[g[:-1]] += 1
            self.ctx_total[o], self.ctx_types[o] = tot, typ
        return self

    def prob(self, gram: tuple) -> float:
        if self.smoothing == "add_k":
            o = len(gram)
            return (self.tables[o].get(gram, 0) + self.k) / (self.ctx_total[o].get(gram[:-1], 0) + self.k * self.V)
        return self._kn(gram)

    def _kn(self, gram: tuple) -> float:
        o, d = len(gram), self.d
        h = gram[:-1]
        tot = self.ctx_total[o].get(h, 0)
        if o == 1:
            # tot = total count at unigram level, types = distinct words seen
            return (max(self.tables[1].get(gram, 0) - d, 0) + d * self.ctx_types[1][()] / self.V) / tot
        lower = self._kn(gram[1:])
        if tot == 0:
            return lower
        return (max(self.tables[o].get(gram, 0) - d, 0) + d * self.ctx_types[o][h] * lower) / tot

    def logprob(self, doc) -> float:
        return sum(math.log(self.prob(g)) for g in self._targets(doc))


class NgramLMClassifier(TextClassifier):
    def fit(self, docs, y):
        p = self.params
        self.n = int(p.get("n", 2))
        min_count = int(p.get("min_count", 2))
        freq = Counter(t for doc in docs for t in doc)
        self.vocab = {w for w, c in freq.items() if c >= min_count}
        V = len(self.vocab) + 2                           # + </s> + <unk>
        docs = [self._map(d) for d in docs]
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.log_prior = np.log(np.array([(y == c).mean() for c in self.classes_]))
        self.lms = []
        for c in self.classes_:
            lm = NgramLM(self.n, V, p.get("smoothing", "kn"), float(p.get("k", 0.1)), float(p.get("d", 0.75)))
            self.lms.append(lm.fit([d for d, yy in zip(docs, y) if yy == c]))
        return self

    def _map(self, doc):
        return [t if t in self.vocab else UNK for t in doc]

    def log_joint(self, docs) -> np.ndarray:
        docs = [self._map(d) for d in docs]
        return np.array([[lp + lm.logprob(d) for lp, lm in zip(self.log_prior, self.lms)] for d in docs])

    def predict_proba(self, docs):
        s = self.log_joint(docs)
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)

    def top_features(self, k, labels):
        # Most class-indicative n-grams at the model's own order (add-1 log ratio, count >= 3).
        n = self.n
        grams = Counter()
        for lm in self.lms:
            grams.update(lm.raw[n])
        keep = [g for g, c in grams.items() if c >= 3 and BOS not in g and EOS not in g and UNK not in g]
        if not keep:
            return super().top_features(k, labels)
        V = len(keep)
        logp = np.array([[math.log((lm.raw[n].get(g, 0) + 1) / (tot + V)) for g in keep]
                         for lm, tot in ((lm, sum(lm.raw[n].values())) for lm in self.lms)])
        vocab = np.array([" ".join(g) for g in keep], dtype=object)
        return top_from_matrix(one_vs_rest_ratio(logp), vocab, self.classes_, labels, k)
