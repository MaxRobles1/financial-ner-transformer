"""Frozen BETO features + logistic regression (no fine-tuning).

BETO reads each sentence once; the vector of the first WordPiece of every word (from
`last_hidden_state`) is that word's feature. A multinomial logistic regression trained on
those vectors predicts the BIO tag, so the pre-trained network is never updated. Words are
the same pre-tokens the from-scratch model is scored on, which keeps the comparison fair.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from finner.data import LABELS

BETO_NAME = "dccuchile/bert-base-spanish-wwm-cased"


class BetoEncoder:
    """Loads BETO once and turns word lists into one 768-d vector per word."""

    def __init__(self, name: str = BETO_NAME, attentions: bool = False) -> None:
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()

        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        kwargs = {"attn_implementation": "eager"} if attentions else {}
        self.model = AutoModel.from_pretrained(name, **kwargs).eval()

    @torch.no_grad()
    def features(self, word_lists: list[list[str]], batch_size: int = 16) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for start in range(0, len(word_lists), batch_size):
            batch = word_lists[start : start + batch_size]
            enc = self.tokenizer(
                batch,
                is_split_into_words=True,
                truncation=True,
                max_length=512,
                padding=True,
                return_tensors="pt",
            )
            hidden = self.model(**enc).last_hidden_state.numpy()
            for row, words in enumerate(batch):
                first: dict[int, int] = {}
                for position, word in enumerate(enc.word_ids(batch_index=row)):
                    if word is not None and word not in first:
                        first[word] = position
                if len(first) != len(words):
                    raise ValueError("sentence too long for BETO (truncated words)")
                out.append(hidden[row, [first[w] for w in range(len(words))]])
        return out


def cached_features(
    encoder_factory, word_lists: list[list[str]], cache_dir: Path
) -> list[np.ndarray]:
    """Features for `word_lists`, computed once and cached by the hash of the input."""
    digest = hashlib.sha256("\n".join(" ".join(w) for w in word_lists).encode()).hexdigest()[:16]
    path = cache_dir / f"beto_{digest}.npz"
    if path.exists():
        data = np.load(path)
        return [data[f"s{i}"] for i in range(len(word_lists))]
    feats = encoder_factory().features(word_lists)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"s{i}": f for i, f in enumerate(feats)})
    return feats


class BetoProbe:
    """Multinomial logistic regression over frozen BETO word vectors."""

    def __init__(self, c: float = 1.0, seed: int = 13) -> None:
        self.clf = LogisticRegression(C=c, max_iter=3000, random_state=seed)

    def fit(self, features: list[np.ndarray], tags: list[list[str]]) -> BetoProbe:
        x = np.concatenate(features)
        y = np.array([LABELS.index(t) for sent in tags for t in sent])
        self.clf.fit(x, y)
        return self

    def predict(self, features: list[np.ndarray]) -> list[list[str]]:
        return [[LABELS[int(i)] for i in self.clf.predict(f)] for f in features]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(
            directory / "probe.npz",
            coef=self.clf.coef_,
            intercept=self.clf.intercept_,
            classes=self.clf.classes_,
        )

    @classmethod
    def load(cls, directory: Path) -> BetoProbe:
        data = np.load(directory / "probe.npz")
        probe = cls()
        probe.clf.coef_ = data["coef"]
        probe.clf.intercept_ = data["intercept"]
        probe.clf.classes_ = data["classes"]
        probe.clf.n_features_in_ = int(data["coef"].shape[1])
        return probe
