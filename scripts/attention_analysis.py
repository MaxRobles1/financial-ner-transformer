"""Attention analysis of the final from-scratch model on test sentences.

Produces per-head attention maps for 5 test sentences (3 fully correct, 2 with errors), the
head profile table, the TASA -> '%' measurement and the erasure test.

Outputs: reports/attention_results.json and reports/figures/head_profile.png (public, no
corpus text); reports/private/ holds the per-sentence maps, which show sentence tokens.
Usage: uv run python scripts/attention_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finner.attention import (
    CATEGORIES,
    erasure_test,
    head_profile,
    sentence_attention,
    tasa_to_percent,
)
from finner.data import is_annotated, load_corpus
from finner.split import hold_out_test
from finner.train import Tagger

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
PRIVATE = ROOT / "reports" / "private"


def pick_sentences(test, predictions, max_tokens: int = 28):
    """3 fully correct and 2 wrong short test sentences with entities (TASA + % first)."""
    correct, wrong = [], []
    for sentence, pred in zip(test, predictions, strict=True):
        if len(sentence.words) > max_tokens or not sentence.spans:
            continue
        (correct if pred == sentence.tags else wrong).append(sentence)

    def order(s):
        return ("%" not in s.words, -len(s.spans), len(s.words))

    correct.sort(key=order)
    wrong.sort(key=order)
    return correct[:3], wrong[: 5 - min(3, len(correct))]


def plot_maps(tagger: Tagger, sentence, title: str, path: Path) -> None:
    tokens, att = sentence_attention(tagger, sentence.words)
    n_layers, n_heads = att.shape[:2]
    size = 0.32 * len(tokens) + 1.5
    fig, axes = plt.subplots(
        n_layers, n_heads, figsize=(size * n_heads, size * n_layers), squeeze=False
    )
    for layer in range(n_layers):
        for head in range(n_heads):
            ax = axes[layer][head]
            ax.imshow(att[layer, head], cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(tokens)), tokens, rotation=90, fontsize=7)
            ax.set_yticks(range(len(tokens)), tokens, fontsize=7)
            ax.set_title(f"layer {layer + 1} · head {head + 1}", fontsize=9)
            ax.set_xlabel("attended (key)", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_profile(profile: np.ndarray, path: Path) -> None:
    n_layers, n_heads, _ = profile.shape
    rows = profile.reshape(n_layers * n_heads, -1)
    labels = [f"L{layer + 1}H{head + 1}" for layer in range(n_layers) for head in range(n_heads)]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(labels) + 1.5))
    ax.imshow(rows, cmap="Blues", vmin=0, vmax=max(0.5, rows.max()))
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(rows.shape[0]):
        for j in range(rows.shape[1]):
            ax.text(j, i, f"{rows[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Average attention mass per head (test sentences)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    documents, _ = load_corpus(ROOT / "data" / "annotated")
    documents = [d for d in documents if is_annotated(d)]
    _, test_docs = hold_out_test(documents)
    test = [s for d in test_docs for s in d.sentences]
    results = json.loads((ROOT / "reports" / "test_results.json").read_text())
    predictions = results["predictions"]["own"]
    tagger = Tagger.load(ROOT / "models" / "own")
    FIG.mkdir(parents=True, exist_ok=True)
    (PRIVATE / "figures").mkdir(parents=True, exist_ok=True)

    correct, wrong = pick_sentences(test, predictions)
    chosen = []
    for i, sentence in enumerate(correct + wrong, start=1):
        status = "correct" if sentence in correct else "with errors"
        path = PRIVATE / "figures" / f"attention_{i}.png"
        plot_maps(tagger, sentence, f"Test sentence {i} ({status})", path)
        chosen.append({"figure": path.name, "status": status, "text": sentence.text})

    profile = head_profile(tagger, test)
    plot_profile(np.array(profile["profile"]), FIG / "head_profile.png")
    payload = {
        "maps": chosen,
        "head_profile": profile,
        "tasa_to_percent": tasa_to_percent(tagger, test),
        "erasure": erasure_test(tagger, test),
    }
    (PRIVATE / "attention_maps.json").write_text(
        json.dumps(chosen, indent=2, ensure_ascii=False) + "\n"
    )
    public = {k: v for k, v in payload.items() if k != "maps"}
    public["maps"] = [{"figure": m["figure"], "status": m["status"]} for m in chosen]
    (ROOT / "reports" / "attention_results.json").write_text(
        json.dumps(public, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({k: payload[k] for k in ("tasa_to_percent", "erasure")}, indent=2))


if __name__ == "__main__":
    main()
