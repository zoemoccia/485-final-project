from .baseline import Baseline
from .fasttext_nn import FastTextNN
from .logreg import LogReg
from .nb import NaiveBayes
from .ngram_lm import NgramLMClassifier

REGISTRY = {
    "baseline": Baseline,
    "nb": NaiveBayes,
    "logreg": LogReg,
    "ngram_lm": NgramLMClassifier,
    "fasttext": FastTextNN,
}


def build(cfg: dict, spec: dict, **override):
    params = dict(spec.get("params") or {})
    params.update(override)
    return REGISTRY[spec["type"]](cfg, **params)
