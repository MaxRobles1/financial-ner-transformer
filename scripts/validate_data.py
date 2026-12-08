"""Check the annotation files and summarize the corpus.

Reports malformed markup, entity counts per type, and two consistency warnings that catch
most annotation slips:

* the same text annotated with different types in different places;
* an annotated entity text that appears elsewhere without annotation (possible miss).

With --write-manifest it also writes data/manifest.json: sources, per-document counts and
entity statistics (no sentence text, so it can be published).

Usage: uv run python scripts/validate_data.py [--write-manifest]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from finner.data import ENTITY_TYPES, is_annotated, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()

    documents, issues = load_corpus(ROOT / "data" / "annotated")
    for issue in issues:
        print(f"ERROR {Path(issue.path).name}:{issue.line}: {issue.message}")

    annotated = [d for d in documents if is_annotated(d)]
    sentences = [s for d in annotated for s in d.sentences]
    counts = Counter(span.label for s in sentences for span in s.spans)
    print(f"\ndocuments: {len(annotated)} annotated / {len(documents)} total")
    print(f"sentences in annotated documents: {len(sentences)}")
    print(f"sentences without entities: {sum(1 for s in sentences if not s.spans)}")
    print("entities: " + ", ".join(f"{t}={counts.get(t, 0)}" for t in ENTITY_TYPES))

    labels_by_text: dict[str, set[str]] = defaultdict(set)
    for s in sentences:
        for surface, label in s.entity_strings():
            labels_by_text[surface].add(label)
    for surface, labels in sorted(labels_by_text.items()):
        if len(labels) > 1:
            print(f"WARN  '{surface}' annotated as {sorted(labels)}")
    for s in sentences:
        covered = [(sp.start, sp.end) for sp in s.spans]
        for surface in labels_by_text:
            if len(surface) < 3:
                continue
            for m in re.finditer(rf"(?<!\w){re.escape(surface)}(?!\w)", s.text):
                inside = any(a <= m.start() and m.end() <= b for a, b in covered)
                if not inside:
                    print(f"WARN  '{surface}' not annotated in {s.doc_id}: {s.text[:90]}")

    if args.write_manifest:
        manifest = {
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "outlet": d.meta.get("outlet"),
                    "kind": d.meta.get("kind"),
                    "date": d.meta.get("date"),
                    "url": d.meta.get("url"),
                    "sentences": len(d.sentences),
                    "entities": dict(Counter(sp.label for s in d.sentences for sp in s.spans)),
                }
                for d in annotated
            ],
            "totals": {
                "documents": len(annotated),
                "sentences": len(sentences),
                "tokens": sum(len(s.tokens) for s in sentences),
                "entities": {t: counts.get(t, 0) for t in ENTITY_TYPES},
            },
            "annotation_sha256": hashlib.sha256(
                "\n".join(f"{s.doc_id}\t{s.text}\t{s.tags}" for s in sentences).encode()
            ).hexdigest(),
            "doubtful_cases": [q for d in annotated for q in d.doubts],
        }
        out = ROOT / "data" / "manifest.json"
        out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
