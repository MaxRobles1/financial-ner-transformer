"""Find financial entities (ENTIDAD, INSTR, MONTO, TASA, PLAZO) in Spanish text.

Usage:
    python inference.py noticia.txt                 # from-scratch mini-Transformer
    python inference.py noticia.txt --model beto    # frozen BETO + logistic regression
    python inference.py noticia.txt --model both    # both, side by side
    python inference.py noticia.txt --json          # machine-readable output
    python inference.py --text "Banxico subió la tasa a 7.25%."   # a text typed inline
    python inference.py --interactive --model both  # type sentences one by one

Run it inside the project environment (`uv run python inference.py ...`).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# BETO is read from the local Hugging Face cache: no network needed during the demo.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ROOT / "src"))

from finner.data import tags_to_spans  # noqa: E402
from finner.text import pretokenize, split_sentences  # noqa: E402

NAMES = {"own": "Mini-Transformer (from scratch)", "beto": "BETO frozen + logistic regression"}


# Models are loaded once per process, so interactive mode answers without reloading them.
@lru_cache(maxsize=1)
def own_tagger():
    from finner.train import Tagger

    return Tagger.load(ROOT / "models" / "own")


@lru_cache(maxsize=1)
def beto_pair():
    from finner.beto_probe import BetoEncoder, BetoProbe

    probe = BetoProbe.load(ROOT / "models" / "beto_probe")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        encoder = BetoEncoder()  # silence the library's loading report
    return encoder, probe


def load_models(models: tuple[str, ...]) -> None:
    """Load the given models now, so the first answer does not wait for them."""
    for model in models:
        own_tagger() if model == "own" else beto_pair()


def predict_own(word_lists: list[list[str]]) -> list[list[str]]:
    return own_tagger().predict(word_lists)


def predict_beto(word_lists: list[list[str]]) -> list[list[str]]:
    encoder, probe = beto_pair()
    return probe.predict(encoder.features(word_lists))


def split_text(text: str) -> list[str]:
    """Sentences of a text; entity offsets returned by `extract` are relative to these."""
    return [s for paragraph in text.split("\n\n") for s in split_sentences(paragraph)]


def extract(text: str, model: str) -> list[dict[str, object]]:
    sentences = split_text(text)
    tokens = [pretokenize(s) for s in sentences]
    word_lists = [[t.text for t in toks] for toks in tokens]
    keep = [i for i, words in enumerate(word_lists) if words]
    if not keep:
        return []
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


def report(text: str, models: tuple[str, ...], as_json: bool) -> None:
    found = {m: extract(text, m) for m in models}
    if as_json:
        print(
            json.dumps(found if len(models) > 1 else found[models[0]], ensure_ascii=False, indent=2)
        )
        return
    for model in models:
        print(f"== {NAMES[model]}: {len(found[model])} entities")
        for entity in found[model]:
            print(f"{entity['type']:8s}\t{entity['text']}\t(sentence {entity['sentence']})")
        print()


def interactive(models: tuple[str, ...], as_json: bool) -> None:
    load_models(models)
    print(f"Models ready: {', '.join(NAMES[m] for m in models)}.")
    print("Type or paste a sentence and press Enter. Ctrl-D or Ctrl-C to quit.\n")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line:
            report(line, models, as_json)


def main() -> None:
    parser = argparse.ArgumentParser(description="Find financial entities in a Spanish text.")
    parser.add_argument("path", type=Path, nargs="?", help="UTF-8 text file, e.g. noticia.txt")
    parser.add_argument("--text", help="tag this text instead of reading a file")
    parser.add_argument(
        "-i", "--interactive", action="store_true", help="tag sentences typed one by one"
    )
    parser.add_argument("--model", choices=("own", "beto", "both"), default="own")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args()

    sources = (args.path is not None) + (args.text is not None) + args.interactive
    if sources != 1:
        parser.error("give exactly one of: a text file, --text or --interactive")
    models = ("own", "beto") if args.model == "both" else (args.model,)

    if args.interactive:
        interactive(models, args.json)
        return
    if args.text is not None:
        text = args.text.strip()
    else:
        if not args.path.is_file():
            raise SystemExit(f"file not found: {args.path}")
        text = args.path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("the text is empty")
    report(text, models, args.json)


if __name__ == "__main__":
    main()
