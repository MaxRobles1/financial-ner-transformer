"""Document-level splits: a fixed test set plus grouped folds for cross-validation.

Every split is made by document, never by sentence: sentences of one article share names,
figures and wording, so splitting inside a document would leak them into the evaluation.
"""

from __future__ import annotations

import random
from collections import defaultdict

from finner.data import Document


def _by_size(documents: list[Document], seed: int) -> list[Document]:
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled, key=lambda d: len(d.sentences), reverse=True)


def hold_out_test(
    documents: list[Document], test_frac: float = 0.2, seed: int = 13
) -> tuple[list[Document], list[Document]]:
    """Hold out roughly `test_frac` of the sentences of each source kind as whole documents."""
    groups: dict[str, list[Document]] = defaultdict(list)
    for document in documents:
        groups[document.meta.get("kind", "unknown")].append(document)
    dev: list[Document] = []
    test: list[Document] = []
    for kind in sorted(groups):
        docs = list(groups[kind])
        random.Random(f"{seed}-{kind}").shuffle(docs)
        target = test_frac * sum(len(d.sentences) for d in docs)
        taken = 0
        for document in docs:
            if taken < target and len(docs) - len(test) > 1:
                test.append(document)
                taken += len(document.sentences)
            else:
                dev.append(document)
    return dev, test


def grouped_folds(documents: list[Document], k: int = 5, seed: int = 13) -> list[list[Document]]:
    """Split documents into k folds with balanced sentence counts (greedy, deterministic)."""
    folds: list[list[Document]] = [[] for _ in range(k)]
    sizes = [0] * k
    for document in _by_size(documents, seed):
        target = min(range(k), key=lambda i: (sizes[i], i))
        folds[target].append(document)
        sizes[target] += len(document.sentences)
    return folds


def inner_validation(
    documents: list[Document], frac: float = 0.15, seed: int = 13
) -> tuple[list[Document], list[Document]]:
    """Carve a small validation set (whole documents) out of a training set for early stopping."""
    docs = list(documents)
    random.Random(seed).shuffle(docs)
    target = frac * sum(len(d.sentences) for d in docs)
    val: list[Document] = []
    taken = 0
    for document in docs:
        if taken >= target:
            break
        val.append(document)
        taken += len(document.sentences)
    train = [d for d in docs if d not in val]
    return train, val
