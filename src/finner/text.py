"""Text utilities shared by data preparation and inference.

`pretokenize` defines the unit that is annotated and evaluated: both models are scored on
these word-level tokens, whatever subword tokenizer they use internally. Numbers keep their
internal separators ("7.50", "12,000"), words are runs of letters, and every other visible
character ("%", "$", ",", "(") is a token of its own, so "7.50%" becomes "7.50" + "%".
Invisible format characters (zero-width spaces, soft hyphens) are not tokens: web text
carries them, and subword tokenizers such as BETO's drop them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+|\S")

# A sentence ends at . ! or ? followed by whitespace and an uppercase start.
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[¿¡\"“«(]?[A-ZÁÉÍÓÚÑ])")
_ABBREVIATIONS = frozenset(
    {"no", "núm", "num", "sr", "sra", "dr", "lic", "ing", "etc", "aprox", "art", "pp", "vs"}
)
_INITIALS_RE = re.compile(r"(?:[a-záéíóúñ]\.)+[a-záéíóúñ]?")


@dataclass(frozen=True)
class Token:
    """A pre-token with its character offsets in the source sentence."""

    text: str
    start: int
    end: int


def pretokenize(text: str) -> list[Token]:
    """Split a sentence into word-level tokens with character offsets."""
    return [
        Token(m.group(), m.start(), m.end())
        for m in _TOKEN_RE.finditer(text)
        if any(unicodedata.category(c) != "Cf" for c in m.group())
    ]


def _ends_with_abbreviation(sentence: str) -> bool:
    last = sentence.rsplit(maxsplit=1)[-1].lower()
    bare = last.rstrip(".")
    if bare in _ABBREVIATIONS:
        return True
    if len(bare) == 1 and bare.isalpha():  # initials such as "H. Congreso"
        return True
    return bool(_INITIALS_RE.fullmatch(last))  # "S.A." or "EE.UU."


def split_sentences(text: str) -> list[str]:
    """Split running text into sentences, without breaking after common abbreviations."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences: list[str] = []
    for piece in _SPLIT_RE.split(text):
        if sentences and _ends_with_abbreviation(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return [s.strip() for s in sentences if s.strip()]
