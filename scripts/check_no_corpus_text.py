"""Fail if any file tracked by git contains text copied from the private corpus.

The source articles are copyrighted, so no sentence (or long fragment) of them may reach
the public repository. The check looks for any run of 8 consecutive words of the corpus
inside tracked text files. Run it before every push.

Usage: uv run python scripts/check_no_corpus_text.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 8
_WORD = re.compile(r"\w+", re.UNICODE)


def shingles(text: str) -> set[tuple[str, ...]]:
    words = [w.lower() for w in _WORD.findall(text)]
    return {tuple(words[i : i + WINDOW]) for i in range(len(words) - WINDOW + 1)}


def main() -> None:
    corpus: set[tuple[str, ...]] = set()
    for folder in ("raw", "annotated"):
        for path in (ROOT / "data" / folder).glob("*.txt"):
            lines = path.read_text(encoding="utf-8").splitlines()
            body = "\n".join(line for line in lines if not line.startswith("#"))
            text = re.sub(r"\[([^\[\]|]+)\|[A-Z]+\]", r"\1", body)
            corpus |= shingles(text)
    if not corpus:
        print("no local corpus found; nothing to compare")
        return
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    leaks = []
    for name in tracked:
        path = ROOT / name
        if path.suffix in {".png", ".pt", ".npz", ".lock"} or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        hits = shingles(text) & corpus
        if hits:
            leaks.append((name, " ".join(next(iter(hits)))))
    for name, sample in leaks:
        print(f"LEAK {name}: '{sample}'")
    print(f"checked {len(tracked)} tracked files against {len(corpus)} corpus fragments")
    sys.exit(1 if leaks else 0)


if __name__ == "__main__":
    main()
