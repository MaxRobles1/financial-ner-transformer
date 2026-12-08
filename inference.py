"""Find financial entities (ENTIDAD, INSTR, MONTO, TASA, PLAZO) in a Spanish text file.

Usage:
    python inference.py noticia.txt                 # from-scratch mini-Transformer
    python inference.py noticia.txt --model beto    # frozen BETO + logistic regression
    python inference.py noticia.txt --model both    # both, side by side
    python inference.py noticia.txt --json          # machine-readable output

Run it inside the project environment (`uv run python inference.py ...`).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# BETO is read from the local Hugging Face cache: no network needed during the demo.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ROOT / "src"))

from finner.data import tags_to_spans  # noqa: E402
from finner.text import pretokenize, split_sentences  # noqa: E402


def predict_own(word_lists: list[list[str]]) -> list[list[str]]:
    from finner.train import Tagger

    return Tagger.load(ROOT / "models" / "own").predict(word_lists)


def predict_beto(word_lists: list[list[str]]) -> list[list[str]]:
    from finner.beto_probe import BetoEncoder, BetoProbe

    probe = BetoProbe.load(ROOT / "models" / "beto_probe")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        encoder = BetoEncoder()  # silence the library's loading report
    return probe.predict(encoder.features(word_lists))


def extract(text: str, model: str) -> list[dict[str, object]]:
    sentences = [s for paragraph in text.split("\n\n") for s in split_sentences(paragraph)]
    tokens = [pretokenize(s) for s in sentences]
    word_lists = [[t.text for t in toks] for toks in tokens]
    keep = [i for i, words in enumerate(word_lists) if words]
    predictor = predict_own if model == "own" else predict_beto
    tags = predictor([word_lists[i] for i in keep])
    entities: list[dict[str, object]] = []
    for i, sentence_tags in zip(keep, tags, strict=True):
        for span in tags_to_spans(tokens[i], sentence_tags):
            entities.append(
                {
                    "sentence": i + 1,
                    "type": span.label,
                    "text": sentences[i][span.start : span.end],
                    "start": span.start,
                    "end": span.end,
                }
            )
    return entities


def main() -> None:
    parser = argparse.ArgumentParser(description="Find financial entities in a Spanish text.")
    parser.add_argument("path", type=Path, help="UTF-8 text file, e.g. noticia.txt")
    parser.add_argument("--model", choices=("own", "beto", "both"), default="own")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args()

    if not args.path.is_file():
        raise SystemExit(f"file not found: {args.path}")
    text = args.path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("the file is empty")
    models = ("own", "beto") if args.model == "both" else (args.model,)
    found = {m: extract(text, m) for m in models}

    if args.json:
        print(
            json.dumps(found if len(models) > 1 else found[models[0]], ensure_ascii=False, indent=2)
        )
        return
    names = {"own": "Mini-Transformer (from scratch)", "beto": "BETO frozen + logistic regression"}
    for model in models:
        print(f"== {names[model]}: {len(found[model])} entities")
        for entity in found[model]:
            print(f"{entity['type']:8s}\t{entity['text']}\t(sentence {entity['sentence']})")
        print()


if __name__ == "__main__":
    main()
