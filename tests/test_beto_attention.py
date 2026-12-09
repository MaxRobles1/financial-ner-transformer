"""The BETO head profile on a hand-made attention pattern (no model download needed)."""

from __future__ import annotations

import numpy as np

from finner.beto_attention import CATEGORIES, profile_sums


def test_profile_sums_counts_each_category():
    tokens = ["[CLS]", "la", "7", "%", "[SEP]"]
    att = np.zeros((1, 1, 5, 5))
    for query in range(1, 5):
        att[0, 0, query, query - 1] = 1.0  # every token looks at the one before it
    sums, queries = profile_sums(tokens, att)
    got = dict(zip(CATEGORIES, sums[0, 0], strict=True))
    assert queries == 3  # "la", "7", "%"; [CLS] and [SEP] are not queries
    assert got["previous"] == 2  # "7" -> "la", "%" -> "7"
    assert got["[CLS]"] == 1  # "la" -> [CLS] counts as [CLS], not as previous
    assert got["digits"] == 1  # "%" -> "7"
    assert got["self"] == got["next"] == got["[SEP]"] == got["%"] == 0
