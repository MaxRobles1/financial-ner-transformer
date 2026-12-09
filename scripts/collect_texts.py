"""Download the articles listed in data/sources.csv and prepare files for annotation.

The client identifies itself as an academic project, honours each site's robots.txt (a page
that robots.txt disallows is skipped, never fetched) and waits between requests. For every
document it writes:

* data/raw/<doc_id>.txt - the article paragraphs as plain text;
* data/annotated/<doc_id>.txt - a header line plus up to N candidate sentences, one per
  line, ready to be annotated with [text|TYPE] markup.

Both folders are private: the articles are copyrighted, so they are never committed (see
.gitignore and scripts/check_no_corpus_text.py). Existing annotation files are never
overwritten, so the script can be re-run safely while annotation is in progress.
Sentences are taken in reading order (8-60 words each); duplicates are skipped.

Usage: uv run python scripts/collect_texts.py [--max-sentences 14]
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import time
import urllib.request
import urllib.robotparser
from pathlib import Path
from urllib.parse import urlsplit

from finner.text import split_sentences

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "financial-ner-transformer/0.1 (academic research project; non-commercial)"
DELAY_SECONDS = 2.0
BOILERPLATE = (
    "La legalidad, veracidad",
    "portal único de trámites",
    "Leer más",
    "Lee también",
    "Te recomendamos",
    "Suscríbete",
    "También te puede interesar",
    "Síguenos",
    "Todos los derechos reservados",
    "newsletter",
    "cookies",
    "| Comunicado",
    "Ver perfil",
    "Elígenos",
    "Foto:",
    "Cuartoscuro",
    "http",
)
MIN_WORDS, MAX_WORDS = 8, 60

_robots: dict[str, urllib.robotparser.RobotFileParser] = {}


def allowed(url: str) -> bool:
    """True if the site's robots.txt lets a generic client fetch `url`."""
    parts = urlsplit(url)
    base = f"{parts.scheme}://{parts.netloc}"
    if base not in _robots:
        parser = urllib.robotparser.RobotFileParser(f"{base}/robots.txt")
        parser.read()
        _robots[base] = parser
    return _robots[base].can_fetch(USER_AGENT, url)


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")


def extract_paragraphs(page: str) -> list[str]:
    page = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", page, flags=re.S | re.I)
    paragraphs: list[str] = []
    for raw in re.findall(r"<p[^>]*>(.*?)</p>", page, flags=re.S | re.I):
        text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"\s+([.,;:%)])", r"\1", text)  # undo spaces left by removed tags
        if len(text.split()) < MIN_WORDS or any(b.lower() in text.lower() for b in BOILERPLATE):
            continue
        if text not in paragraphs:
            paragraphs.append(text)
    return paragraphs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-sentences", type=int, default=14)
    args = parser.parse_args()

    raw_dir, ann_dir = ROOT / "data" / "raw", ROOT / "data" / "annotated"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()  # sentences already collected, so no sentence is in two documents
    for path in ann_dir.glob("*.txt"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                seen.add(re.sub(r"\[([^\[\]|]+)\|[A-Z]*\]", r"\1", line).strip().lower())
    total = 0
    with (ROOT / "data" / "sources.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        doc_id, url = row["doc_id"], row["url"]
        ann_path = ann_dir / f"{doc_id}.txt"
        if ann_path.exists():
            print(f"skip  {doc_id:28s} (annotation file already exists)")
            continue
        if not allowed(url):
            print(f"ROBOTS {doc_id:27s} disallowed by robots.txt, not fetched")
            continue
        try:
            paragraphs = extract_paragraphs(fetch(url))
        except Exception as exc:  # network errors are reported, not fatal
            print(f"FAIL  {doc_id:28s} {type(exc).__name__}: {exc}")
            continue
        finally:
            time.sleep(DELAY_SECONDS)
        chosen: list[str] = []
        for paragraph in paragraphs:
            for sentence in split_sentences(paragraph):
                n_words = len(sentence.split())
                key = sentence.lower()
                noisy = any(b.lower() in key for b in BOILERPLATE)
                if MIN_WORDS <= n_words <= MAX_WORDS and key not in seen and not noisy:
                    seen.add(key)
                    chosen.append(sentence)
        chosen = chosen[: args.max_sentences]
        if not chosen:
            print(f"EMPTY {doc_id:28s} no usable sentences")
            continue
        (raw_dir / f"{doc_id}.txt").write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
        header = (
            f"# doc: {doc_id} | outlet: {row['outlet']} | kind: {row['kind']} "
            f"| date: {row['date']} | url: {url}"
        )
        ann_path.write_text(header + "\n" + "\n".join(chosen) + "\n", encoding="utf-8")
        total += len(chosen)
        print(f"ok    {doc_id:28s} {len(chosen):3d} sentences")
    print(f"total new sentences: {total}")


if __name__ == "__main__":
    main()
