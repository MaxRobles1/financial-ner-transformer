"""Entity-level evaluation (seqeval) and error analysis on word-level BIO tags."""

from __future__ import annotations

from collections import Counter
from typing import Any

from seqeval.metrics import classification_report

from finner.data import ENTITY_TYPES, Sentence, Span, tags_to_spans


def entity_report(y_true: list[list[str]], y_pred: list[list[str]]) -> dict[str, Any]:
    """Precision, recall, F1 and support per entity type plus micro average.

    An entity counts as correct only if its type and both boundaries match (seqeval default
    mode, the CoNLL convention).
    """
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    out: dict[str, Any] = {}
    for key in (*ENTITY_TYPES, "micro avg"):
        if key in report:
            row = report[key]
            out["micro" if key == "micro avg" else key] = {
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1-score"]),
                "support": int(row["support"]),
            }
    out["invalid_bio_rate"] = invalid_bio_rate(y_pred)
    return out


def invalid_bio_rate(y_pred: list[list[str]]) -> float:
    """Share of predicted entities that start with I- (no matching B- before them)."""
    starts = invalid = 0
    for tags in y_pred:
        previous = "O"
        for tag in tags:
            if tag.startswith("B-"):
                starts += 1
            elif tag.startswith("I-") and previous[2:] != tag[2:]:
                starts += 1
                invalid += 1
            previous = tag
    return invalid / starts if starts else 0.0


def _key(sentence: Sentence, span: Span) -> tuple[str, str]:
    return sentence.text[span.start : span.end].lower(), span.label


def seen_unseen_recall(
    train: list[Sentence], test: list[Sentence], y_pred: list[list[str]]
) -> dict[str, Any]:
    """Recall on test entities whose (text, type) did / did not occur in training."""
    known = {_key(s, sp) for s in train for sp in s.spans}
    stats = {"seen": [0, 0], "unseen": [0, 0]}
    for sentence, tags in zip(test, y_pred, strict=True):
        predicted = set(tags_to_spans(sentence.tokens, tags))
        for span in tags_to_spans(sentence.tokens, sentence.tags):
            group = "seen" if _key(sentence, span) in known else "unseen"
            stats[group][1] += 1
            stats[group][0] += span in predicted
    return {g: {"recall": (hit / n if n else 0.0), "entities": n} for g, (hit, n) in stats.items()}


def error_analysis(
    test: list[Sentence], y_pred: list[list[str]], max_examples: int = 6
) -> dict[str, Any]:
    """Classify every mistake as type, boundary, type+boundary, missed or spurious."""
    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, str]]] = {}
    for sentence, tags in zip(test, y_pred, strict=True):
        gold = tags_to_spans(sentence.tokens, sentence.tags)
        pred = tags_to_spans(sentence.tokens, tags)

        def text(span: Span, s: Sentence = sentence) -> str:
            return s.text[span.start : span.end]

        for g in gold:
            if g in pred:
                continue
            overlap = [p for p in pred if p.start < g.end and g.start < p.end]
            if any(p.start == g.start and p.end == g.end for p in overlap):
                kind = "type"
            elif any(p.label == g.label for p in overlap):
                kind = "boundary"
            elif overlap:
                kind = "type+boundary"
            else:
                kind = "missed"
            counts[kind] += 1
            found = ", ".join(f"{text(p)} [{p.label}]" for p in overlap) or "-"
            examples.setdefault(kind, []).append(
                {"sentence": sentence.text, "gold": f"{text(g)} [{g.label}]", "predicted": found}
            )
        for p in pred:
            if not any(p.start < g.end and g.start < p.end for g in gold):
                counts["spurious"] += 1
                examples.setdefault("spurious", []).append(
                    {"sentence": sentence.text, "gold": "-", "predicted": f"{text(p)} [{p.label}]"}
                )
    return {
        "counts": dict(counts),
        "examples": {k: v[:max_examples] for k, v in examples.items()},
    }
