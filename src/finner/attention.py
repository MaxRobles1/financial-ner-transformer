"""Attention analysis of the from-scratch tagger: head profiles and the erasure test.

Attention weights say where a token *looked*, not why the model decided; the erasure test
checks whether hiding the most-attended tokens hurts the prediction more than hiding random
ones (Jain & Wallace 2019; Wiegreffe & Pinter 2019).
"""

from __future__ import annotations

import random
import re
from typing import Any

import numpy as np
import torch

from finner.data import LABEL2ID, Sentence
from finner.tokenization import CLS
from finner.train import Tagger

_DIGIT = re.compile(r"\d")
CATEGORIES = ("previous", "self", "next", "<cls>", "digits", "%")


@torch.no_grad()
def sentence_attention(tagger: Tagger, words: list[str]) -> tuple[list[str], np.ndarray]:
    """Subtoken strings and attention weights with shape (layers, heads, T, T)."""
    tagger.model.eval()
    item = tagger.encode(words)
    ids = torch.tensor([item["ids"]])
    _, attentions = tagger.model(ids)
    encoding = tagger.tokenizer.encode(words, is_pretokenized=True, add_special_tokens=False)
    tokens = [CLS, *encoding.tokens]
    return tokens, torch.stack([a[0] for a in attentions]).numpy()


def head_profile(tagger: Tagger, sentences: list[Sentence]) -> dict[str, Any]:
    """Average attention mass each head puts on token categories (Clark et al. 2019 style)."""
    sums: np.ndarray | None = None
    count = 0
    for sentence in sentences:
        tokens, att = sentence_attention(tagger, sentence.words)
        n_layers, n_heads, length, _ = att.shape
        if sums is None:
            sums = np.zeros((n_layers, n_heads, len(CATEGORIES)))
        digits = [i for i, t in enumerate(tokens) if _DIGIT.search(t)]
        percent = [i for i, t in enumerate(tokens) if t == "%"]
        for query in range(1, length):
            row = att[:, :, query, :]
            sums[:, :, 0] += row[:, :, query - 1] if query > 1 else 0.0
            sums[:, :, 1] += row[:, :, query]
            sums[:, :, 2] += row[:, :, query + 1] if query + 1 < length else 0.0
            sums[:, :, 3] += row[:, :, 0]
            sums[:, :, 4] += row[:, :, digits].sum(-1) if digits else 0.0
            sums[:, :, 5] += row[:, :, percent].sum(-1) if percent else 0.0
            count += 1
    profile = sums / max(count, 1)
    return {"categories": list(CATEGORIES), "profile": profile.tolist()}


def tasa_to_percent(tagger: Tagger, sentences: list[Sentence]) -> dict[str, Any]:
    """Attention from TASA subtokens (other than '%') to '%', against non-entity tokens."""
    tasa_mass: list[np.ndarray] = []
    other_mass: list[np.ndarray] = []
    uniform: list[float] = []
    for sentence in sentences:
        if "%" not in sentence.words:
            continue
        tokens, att = sentence_attention(tagger, sentence.words)
        encoding = tagger.tokenizer.encode(
            sentence.words, is_pretokenized=True, add_special_tokens=False
        )
        word_ids = [None, *encoding.word_ids]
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


def _hide(
    model: torch.nn.Module,
    ids: torch.Tensor,
    base_mask: torch.Tensor,
    keys: list[int],
    position: int,
    label: int,
) -> tuple[float, bool]:
    """Probability of `label` at `position` when `keys` are hidden from every layer."""
    mask = base_mask.clone()
    mask[0, keys] = True
    p = model(ids, mask)[0].softmax(-1)[0, position]
    return float(p[label]), int(p.argmax()) != label


@torch.no_grad()
def erasure_test(
    tagger: Tagger,
    sentences: list[Sentence],
    k: int = 3,
    n_random: int = 5,
    seed: int = 13,
) -> dict[str, Any]:
    """Hide the k most-attended tokens (last layer, mean over heads) vs k random ones.

    For every entity word the model gets right, keys are hidden from every attention layer
    and the drop in the probability of the correct label is measured at the word's first
    subtoken.
    """
    rng = random.Random(seed)
    model = tagger.model.eval()
    top_drops, random_drops = [], []
    top_flips = random_flips = 0
    for sentence in sentences:
        item = tagger.encode(sentence.words)
        ids = torch.tensor([item["ids"]])
        base_mask = ids.eq(0)
        logits, attentions = model(ids, base_mask)
        probs = logits.softmax(-1)[0]
        last = attentions[-1][0].mean(0)  # (T, T)
        for word, position in enumerate(item["first"]):
            gold = sentence.tags[word]
            label = LABEL2ID[gold]
            if gold == "O" or int(probs[position].argmax()) != label:
                continue
            candidates = [j for j in range(1, ids.shape[1]) if j != position]
            if len(candidates) < 2 * k:
                continue
            ranked = sorted(candidates, key=lambda j: float(last[position, j]), reverse=True)

            original = float(probs[position, label])
            p_top, flip = _hide(model, ids, base_mask, ranked[:k], position, label)
            top_drops.append(original - p_top)
            top_flips += flip
            drops = []
            for _ in range(n_random):
                p_rand, flip_r = _hide(
                    model, ids, base_mask, rng.sample(candidates, k), position, label
                )
                drops.append(original - p_rand)
                random_flips += flip_r
            random_drops.append(float(np.mean(drops)))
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
