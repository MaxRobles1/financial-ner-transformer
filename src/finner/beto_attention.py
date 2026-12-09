"""Attention analysis of frozen BETO, mirroring `finner.attention` for the from-scratch model.

Same test sentences and the same three measurements: the attention mass each head puts on
token categories (Clark et al. 2019), the attention from TASA tokens to '%', and the erasure
test. BETO adds a [SEP] token, which Clark et al. found many BERT heads use as a no-op
target, so it gets its own category. The erasure test scores the frozen probe on BETO's
last hidden state; a hidden key is removed from every layer through the attention mask.
"""

from __future__ import annotations

import random
import re
from typing import Any

import numpy as np
import torch

from finner.beto_probe import BetoEncoder, BetoProbe
from finner.data import LABELS, Sentence

_DIGIT = re.compile(r"\d")
CATEGORIES = ("previous", "self", "next", "[CLS]", "[SEP]", "digits", "%")


def _encode(encoder: BetoEncoder, words: list[str]):
    return encoder.tokenizer(
        words, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt"
    )


@torch.no_grad()
def beto_attention(
    encoder: BetoEncoder, words: list[str]
) -> tuple[list[str], list[int | None], np.ndarray]:
    """WordPiece tokens, their word index (None for [CLS]/[SEP]) and attentions.

    The attention array has shape (layers, heads, T, T); the encoder must be built with
    `attentions=True` (eager attention), since fused kernels do not return the weights.
    """
    enc = _encode(encoder, words)
    out = encoder.model(**enc, output_attentions=True)
    tokens = encoder.tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
    return tokens, enc.word_ids(0), torch.stack([a[0] for a in out.attentions]).numpy()


def profile_sums(tokens: list[str], att: np.ndarray) -> tuple[np.ndarray, int]:
    """Attention mass per head and category, summed over the queries, and the query count.

    Queries are the word pieces between [CLS] and [SEP]. "previous" and "next" only count
    real neighbours, so the first piece's previous ([CLS]) and the last piece's next
    ([SEP]) fall in their own categories instead.
    """
    n_layers, n_heads, length, _ = att.shape
    sums = np.zeros((n_layers, n_heads, len(CATEGORIES)))
    sep = length - 1
    digits = [i for i, t in enumerate(tokens) if _DIGIT.search(t)]
    percent = [i for i, t in enumerate(tokens) if t == "%"]
    for query in range(1, sep):
        row = att[:, :, query, :]
        if query > 1:
            sums[:, :, 0] += row[:, :, query - 1]
        sums[:, :, 1] += row[:, :, query]
        if query + 1 < sep:
            sums[:, :, 2] += row[:, :, query + 1]
        sums[:, :, 3] += row[:, :, 0]
        sums[:, :, 4] += row[:, :, sep]
        if digits:
            sums[:, :, 5] += row[:, :, digits].sum(-1)
        if percent:
            sums[:, :, 6] += row[:, :, percent].sum(-1)
    return sums, max(sep - 1, 0)


def head_profile(encoder: BetoEncoder, sentences: list[Sentence]) -> dict[str, Any]:
    """Average attention mass each head puts on each token category."""
    total: np.ndarray | None = None
    count = 0
    for sentence in sentences:
        tokens, _, att = beto_attention(encoder, sentence.words)
        sums, n = profile_sums(tokens, att)
        total = sums if total is None else total + sums
        count += n
    assert total is not None, "no sentences"
    return {"categories": list(CATEGORIES), "profile": (total / max(count, 1)).tolist()}


def tasa_to_percent(encoder: BetoEncoder, sentences: list[Sentence]) -> dict[str, Any]:
    """Attention from TASA word pieces (other than '%') to '%', against non-entity pieces."""
    tasa_mass: list[np.ndarray] = []
    other_mass: list[np.ndarray] = []
    uniform: list[float] = []
    for sentence in sentences:
        if "%" not in sentence.words:
            continue
        tokens, word_ids, att = beto_attention(encoder, sentence.words)
        percent = [i for i, t in enumerate(tokens) if t == "%"]
        for position, word in enumerate(word_ids):
            if word is None or tokens[position] == "%":
                continue
            mass = att[:, :, position, percent].sum(-1)  # (layers, heads)
            if sentence.tags[word].endswith("TASA"):
                tasa_mass.append(mass)
                uniform.append(len(percent) / len(tokens))
            elif sentence.tags[word] == "O":
                other_mass.append(mass)
    if not tasa_mass:
        return {"queries": 0}
    return {
        "queries": len(tasa_mass),
        "tasa_to_percent": np.mean(tasa_mass, axis=0).tolist(),
        "other_to_percent": np.mean(other_mass, axis=0).tolist() if other_mass else None,
        "uniform_baseline": float(np.mean(uniform)),
    }


def _probe_probs(probe: BetoProbe, hidden: np.ndarray) -> np.ndarray:
    """Class probabilities of the logistic-regression probe (columns follow `classes_`)."""
    logits = hidden @ probe.clf.coef_.T + probe.clf.intercept_
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=-1, keepdims=True)


@torch.no_grad()
def predict_tags(encoder: BetoEncoder, probe: BetoProbe, sentence: Sentence) -> list[str]:
    """Probe tags from this encoder's features (to check they match the saved predictions)."""
    enc = _encode(encoder, sentence.words)
    hidden = encoder.model(**enc).last_hidden_state[0].numpy()
    first: dict[int, int] = {}
    for position, word in enumerate(enc.word_ids(0)):
        if word is not None and word not in first:
            first[word] = position
    probs = _probe_probs(probe, hidden[[first[w] for w in range(len(sentence.words))]])
    return [LABELS[int(probe.clf.classes_[i])] for i in probs.argmax(axis=-1)]


@torch.no_grad()
def erasure_test(
    encoder: BetoEncoder,
    probe: BetoProbe,
    sentences: list[Sentence],
    k: int = 3,
    n_random: int = 5,
    seed: int = 13,
) -> dict[str, Any]:
    """Hide the k most-attended pieces (last layer, mean over heads) vs k random ones.

    Same protocol as `finner.attention.erasure_test`: for every entity word the probe gets
    right, measured at the word's first piece. [CLS], [SEP] and the query itself are never
    hidden, so both the attended and the random keys are ordinary word pieces.
    """
    rng = random.Random(seed)
    classes = [int(c) for c in probe.clf.classes_]
    top_drops, random_drops = [], []
    top_flips = random_flips = 0
    for sentence in sentences:
        enc = _encode(encoder, sentence.words)
        out = encoder.model(**enc, output_attentions=True)
        last = out.attentions[-1][0].mean(0).numpy()  # (T, T)
        probs = _probe_probs(probe, out.last_hidden_state[0].numpy())
        length = last.shape[0]
        first: dict[int, int] = {}
        for position, word in enumerate(enc.word_ids(0)):
            if word is not None and word not in first:
                first[word] = position
        for word, position in sorted(first.items()):
            gold = sentence.tags[word]
            if gold == "O" or LABELS.index(gold) not in classes:
                continue
            column = classes.index(LABELS.index(gold))
            if int(probs[position].argmax()) != column:
                continue
            candidates = [j for j in range(1, length - 1) if j != position]
            if len(candidates) < 2 * k:
                continue
            ranked = sorted(candidates, key=lambda j: float(last[position, j]), reverse=True)
            hidden_sets = [ranked[:k]] + [rng.sample(candidates, k) for _ in range(n_random)]
            masks = torch.ones((len(hidden_sets), length), dtype=torch.long)
            for row, keys in enumerate(hidden_sets):
                masks[row, keys] = 0
            batch = {
                "input_ids": enc["input_ids"].repeat(len(hidden_sets), 1),
                "token_type_ids": enc["token_type_ids"].repeat(len(hidden_sets), 1),
                "attention_mask": masks,
            }
            hidden = encoder.model(**batch).last_hidden_state[:, position].numpy()
            masked = _probe_probs(probe, hidden)
            original = float(probs[position, column])
            top_drops.append(original - float(masked[0, column]))
            top_flips += int(masked[0].argmax()) != column
            random_drops.append(float(np.mean(original - masked[1:, column])))
            random_flips += int((masked[1:].argmax(axis=-1) != column).sum())
    n = len(top_drops)
    if not n:
        return {"cases": 0}
    return {
        "cases": n,
        "k": k,
        "mean_drop_top": float(np.mean(top_drops)),
        "mean_drop_random": float(np.mean(random_drops)),
        "flip_rate_top": top_flips / n,
        "flip_rate_random": random_flips / (n * n_random),
        "share_top_hurts_more": float(np.mean(np.array(top_drops) > np.array(random_drops))),
    }
