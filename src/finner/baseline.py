"""A no-learning floor: number patterns plus a dictionary of training entities.

* TASA: number + "%", or number + "puntos base/porcentuales" / "pb".
* MONTO: optional "$" + number + optional "mil" + "millones/billones/mdp/mmdp"
  (+ "de pesos/dólares").
* PLAZO: number (or "un/una") + "días/meses/años/semanas".
* ENTIDAD / INSTR (and anything else): exact, longest match of entity strings seen in
  training.

If the mini-Transformer cannot beat this, it has learned little beyond surface patterns.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from finner.data import Sentence

_NUMBER = re.compile(r"^\d+(?:[.,]\d+)*$")
_SCALE = {"millones", "millón", "billones", "mdp", "mmdp", "mdd"}
_CURRENCY = {"pesos", "dólares", "dolares", "euros"}
_TIME = {"día", "días", "mes", "meses", "año", "años", "semana", "semanas"}


def _match_pattern(words: list[str], i: int) -> tuple[int, str] | None:
    """Length and type of a numeric entity starting at word i, if any."""
    n = len(words)
    j = i + 1 if words[i] == "$" else i
    if j < n and _NUMBER.match(words[j]):
        k = j + 1
        if k < n and words[k] == "%" and j == i:
            return k + 1 - i, "TASA"
        if k + 1 < n and words[k] == "puntos" and words[k + 1] in ("base", "porcentuales"):
            return k + 2 - i, "TASA"
        if k < n and words[k] == "pb":
            return k + 1 - i, "TASA"
        if k < n and words[k] == "mil":
            k += 1
        if k < n and words[k].lower() in _SCALE:
            k += 1
            if k + 1 < n and words[k] == "de" and words[k + 1].lower() in _CURRENCY:
                k += 2
            return k - i, "MONTO"
        if j == i and k < n and words[k].lower() in _TIME:
            return k + 1 - i, "PLAZO"
    if words[i].lower() in ("un", "una") and i + 1 < n and words[i + 1].lower() in _TIME:
        return 2, "PLAZO"
    return None


class RuleBaseline:
    def __init__(self) -> None:
        self.gazetteer: dict[tuple[str, ...], str] = {}
        self.max_len = 0

    def fit(self, sentences: list[Sentence]) -> RuleBaseline:
        votes: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        for sentence in sentences:
            for span in sentence.spans:
                words = tuple(
                    t.text for t in sentence.tokens if span.start <= t.start and t.end <= span.end
                )
                votes[words][span.label] += 1
        self.gazetteer = {w: c.most_common(1)[0][0] for w, c in votes.items()}
        self.max_len = max((len(w) for w in self.gazetteer), default=0)
        return self

    def _tag(self, words: list[str]) -> list[str]:
        tags = ["O"] * len(words)
        i = 0
        while i < len(words):
            found = _match_pattern(words, i)
            if found is None:
                for length in range(min(self.max_len, len(words) - i), 0, -1):
                    label = self.gazetteer.get(tuple(words[i : i + length]))
                    if label:
                        found = (length, label)
                        break
            if found is None:
                i += 1
                continue
            length, label = found
            tags[i] = f"B-{label}"
            for k in range(i + 1, i + length):
                tags[k] = f"I-{label}"
            i += length
        return tags

    def predict(self, word_lists: list[list[str]]) -> list[list[str]]:
        return [self._tag(words) for words in word_lists]
