"""fastText-style neural classifier (Joulin et al., 2017).

Each document = mean of its word embeddings and hashed-bigram embeddings, followed by one
linear layer. Trains in minutes on a CPU. Early stopping on a validation split carved
out of the training data (the test set is never seen during training or tuning).
"""
from __future__ import annotations

import copy
import zlib
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from .base import TextClassifier, top_from_matrix


class _Net(nn.Module):
    def __init__(self, n_emb, dim, n_classes, dropout):
        super().__init__()
        self.emb = nn.EmbeddingBag(n_emb, dim, mode="mean", sparse=True)   # sparse grads: only touched rows update
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(dim, n_classes)
        nn.init.uniform_(self.emb.weight, -1.0 / dim, 1.0 / dim)

    def forward(self, ids, offsets):
        return self.out(self.drop(self.emb(ids, offsets)))


class FastTextNN(TextClassifier):
    def _encode(self, doc):
        ids = [self.w2i.get(t, 0) for t in doc]
        if self.buckets:
            base = len(self.w2i) + 1
            ids += [base + zlib.crc32(f"{a} {b}".encode()) % self.buckets for a, b in zip(doc, doc[1:])]
        return ids or [0]

    def _batches(self, enc, idx, bs):
        for s in range(0, len(idx), bs):
            chunk = [enc[i] for i in idx[s:s + bs]]
            offsets = torch.tensor([0] + [len(c) for c in chunk[:-1]]).cumsum(0)
            yield idx[s:s + bs], torch.tensor([t for c in chunk for t in c]), offsets

    def _logits(self, enc, bs=1024):
        self.net.eval()
        out = []
        with torch.no_grad():
            for _, ids, off in self._batches(enc, np.arange(len(enc)), bs):
                out.append(self.net(ids, off))
        return torch.cat(out).numpy()

    def fit(self, docs, y):
        p = self.params
        seed = self.cfg["seed"]
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        y_idx = np.searchsorted(self.classes_, y)

        tr, va = train_test_split(np.arange(len(docs)), test_size=p.get("val_frac", 0.1),
                                  stratify=y_idx, random_state=seed)
        freq = Counter(t for i in tr for t in docs[i])
        words = sorted(w for w, c in freq.items() if c >= p.get("min_count", 2))
        self.w2i = {w: i + 1 for i, w in enumerate(words)}          # 0 = unknown
        self.buckets = int(p.get("bigram_buckets", 0))
        enc = [self._encode(d) for d in docs]

        dim = int(p.get("dim", 64))
        self.net = _Net(len(self.w2i) + 1 + self.buckets, dim, len(self.classes_), p.get("dropout", 0.2))
        lr = float(p.get("lr", 0.005))
        opts = [torch.optim.SparseAdam(list(self.net.emb.parameters()), lr=lr),
                torch.optim.Adam(list(self.net.out.parameters()), lr=lr)]
        loss_fn = nn.CrossEntropyLoss()
        yt = torch.tensor(y_idx)

        best, best_state, bad = -1.0, None, 0
        self.history = []
        for epoch in range(int(p.get("epochs", 10))):
            self.net.train()
            order = tr[rng.permutation(len(tr))]
            total = 0.0
            for bidx, ids, off in self._batches(enc, order, int(p.get("batch_size", 64))):
                for o in opts:
                    o.zero_grad()
                loss = loss_fn(self.net(ids, off), yt[bidx])
                loss.backward()
                for o in opts:
                    o.step()
                total += loss.item() * len(bidx)
            val_pred = self._logits([enc[i] for i in va]).argmax(1)
            f1 = f1_score(y_idx[va], val_pred, average="macro")
            self.history.append({"epoch": epoch + 1, "train_loss": total / len(tr), "val_macro_f1": f1})
            if f1 > best:
                best, best_state, bad = f1, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= int(p.get("patience", 2)):
                    break
        self.net.load_state_dict(best_state)
        self.best_val_f1 = best
        return self

    def predict_proba(self, docs):
        z = self._logits([self._encode(d) for d in docs])
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def top_features(self, k, labels):
        # The model is linear after mean pooling, so a word's pull toward class c is W_c . e_w.
        if not self.w2i:
            return super().top_features(k, labels)
        with torch.no_grad():
            E = self.net.emb.weight[1:len(self.w2i) + 1]
            S = (self.net.out.weight @ E.T).numpy()
        S = S - S.mean(axis=0, keepdims=True)
        vocab = np.array(sorted(self.w2i, key=self.w2i.get), dtype=object)
        return top_from_matrix(S, vocab, self.classes_, labels, k)
