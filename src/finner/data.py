"""Corpus loading: inline [text|TYPE] markup -> character spans -> word tokens -> BIO tags.

Annotations are stored as character spans, not as per-token tags, so they do not depend on
any tokenizer. Tags are derived here with the shared pre-tokenizer (finner.text), which is
the unit both models are evaluated on.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from finner.text import Token, pretokenize

ENTITY_TYPES: tuple[str, ...] = ("ENTIDAD", "INSTR", "MONTO", "TASA", "PLAZO")
LABELS: tuple[str, ...] = ("O", *(f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")))
LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}

_MARKUP_RE = re.compile(r"\[([^\[\]|]+)\|([^\[\]|]*)\]")
_HEADER_RE = re.compile(r"^#\s*doc:\s*(.+)$")


class AnnotationError(ValueError):
    """A sentence whose markup cannot be turned into consistent BIO tags."""


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str


@dataclass
class Sentence:
    doc_id: str
    text: str
    spans: list[Span]
    tokens: list[Token] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    @property
    def words(self) -> list[str]:
        return [t.text for t in self.tokens]

    def entity_strings(self) -> list[tuple[str, str]]:
        """(surface text, type) of every annotated entity."""
        return [(self.text[s.start : s.end], s.label) for s in self.spans]


@dataclass
class Document:
    doc_id: str
    meta: dict[str, str]
    sentences: list[Sentence]
    doubts: list[str]


@dataclass
class Issue:
    path: str
    line: int
    message: str


def parse_markup(line: str) -> tuple[str, list[Span]]:
    """Remove [text|TYPE] markup and return the plain sentence with its entity spans."""
    plain: list[str] = []
    spans: list[Span] = []
    cursor = 0
    length = 0
    for match in _MARKUP_RE.finditer(line):
        label = match.group(2).strip()
        if label not in ENTITY_TYPES:
            raise AnnotationError(f"unknown entity type '{label}' in '{match.group(0)}'")
        before = line[cursor : match.start()]
        plain.append(before)
        length += len(before)
        surface = match.group(1)
        lead = len(surface) - len(surface.lstrip())
        trail = len(surface) - len(surface.rstrip())
        plain.append(surface)
        start = length + lead
        end = length + len(surface) - trail
        if end <= start:
            raise AnnotationError(f"empty entity in '{match.group(0)}'")
        spans.append(Span(start, end, label))
        length += len(surface)
        cursor = match.end()
    plain.append(line[cursor:])
    text = "".join(plain)
    leftover = re.search(r"\|(ENTIDAD|INSTR|MONTO|TASA|PLAZO)\]", text)
    if leftover:
        raise AnnotationError(f"unbalanced markup near '{leftover.group(0)}'")
    return text, spans


def spans_to_tags(tokens: list[Token], spans: list[Span]) -> list[str]:
    """BIO tags for word tokens; every span must start and end on token boundaries."""
    tags = ["O"] * len(tokens)
    starts = {t.start: i for i, t in enumerate(tokens)}
    ends = {t.end: i for i, t in enumerate(tokens)}
    for span in sorted(spans, key=lambda s: s.start):
        if span.start not in starts or span.end not in ends:
            raise AnnotationError(
                f"entity [{span.start}:{span.end}] {span.label} cuts a word in half"
            )
        first, last = starts[span.start], ends[span.end]
        if any(tag != "O" for tag in tags[first : last + 1]):
            raise AnnotationError(f"overlapping entities at token {first}")
        tags[first] = f"B-{span.label}"
        for i in range(first + 1, last + 1):
            tags[i] = f"I-{span.label}"
    return tags


def tags_to_spans(tokens: list[Token], tags: list[str]) -> list[Span]:
    """Decode BIO tags into character spans (an I- without a preceding B- starts an entity)."""
    spans: list[Span] = []
    start = end = None
    label = None
    for token, tag in zip(tokens, tags, strict=True):
        prefix, _, kind = tag.partition("-")
        continues = prefix == "I" and kind == label and start is not None
        if continues:
            end = token.end
            continue
        if start is not None:
            spans.append(Span(start, end, label))
            start = end = label = None
        if prefix in ("B", "I"):
            start, end, label = token.start, token.end, kind
    if start is not None:
        spans.append(Span(start, end, label))
    return spans


def make_sentence(doc_id: str, line: str) -> Sentence:
    text, spans = parse_markup(line)
    tokens = pretokenize(text)
    return Sentence(doc_id, text, spans, tokens, spans_to_tags(tokens, spans))


def _parse_header(line: str) -> dict[str, str]:
    meta = {}
    for part in line.split("|"):
        key, _, value = part.partition(":")
        if value:
            meta[key.strip().lstrip("#").strip()] = value.strip()
    return meta


def load_document(path: Path) -> tuple[Document, list[Issue]]:
    """Read one annotation file. Malformed sentences are reported as issues and skipped."""
    issues: list[Issue] = []
    meta: dict[str, str] = {}
    sentences: list[Sentence] = []
    doubts: list[str] = []
    doc_id = path.stem
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if _HEADER_RE.match(line):
            meta = _parse_header(line[1:])
            doc_id = meta.get("doc", doc_id)
            continue
        if line.startswith("#"):
            note = line.lstrip("#").strip()
            if note.lower().startswith("duda"):
                doubts.append(note.partition(":")[2].strip())
            continue
        try:
            sentences.append(make_sentence(doc_id, line))
        except AnnotationError as exc:
            issues.append(Issue(str(path), number, str(exc)))
    return Document(doc_id, meta, sentences, doubts), issues


def load_corpus(directory: Path) -> tuple[list[Document], list[Issue]]:
    documents: list[Document] = []
    issues: list[Issue] = []
    for path in sorted(directory.glob("*.txt")):
        document, doc_issues = load_document(path)
        documents.append(document)
        issues.extend(doc_issues)
    return documents, issues


def is_annotated(document: Document) -> bool:
    """A document counts as annotated once any of its sentences carries an entity."""
    return any(s.spans for s in document.sentences)
