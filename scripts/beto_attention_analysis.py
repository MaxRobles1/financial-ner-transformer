"""The attention analysis of scripts/attention_analysis.py, repeated on frozen BETO.

Same test sentences, same measurements (head profile, TASA -> '%', erasure test with the
saved probe), so the two models can be compared head to head. Before measuring, the script
checks that the probe, fed by this encoder, reproduces the saved test predictions.

Outputs: reports/beto_attention_results.json and reports/figures/beto_head_profile.png
(public, no corpus text); reports/private/figures/beto_attention_<i>.png shows, for the
sentences mapped in reports/private/attention_maps.json, the three heads that stand out.
Usage: uv run python scripts/beto_attention_analysis.py (BETO must be in the local cache).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finner.beto_attention import (
    CATEGORIES,
    beto_attention,
    erasure_test,
    head_profile,
    predict_tags,
    tasa_to_percent,
)
from finner.beto_probe import BetoEncoder, BetoProbe
from finner.data import is_annotated, load_corpus
from finner.split import hold_out_test

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
PRIVATE = ROOT / "reports" / "private"


def top_heads(matrix: np.ndarray, n: int = 3) -> list[dict]:
    """The n heads with the largest value in a (layers, heads) matrix, 1-based."""
    order = np.argsort(matrix, axis=None)[::-1][:n]
    return [
        {
            "head": f"L{i // matrix.shape[1] + 1}H{i % matrix.shape[1] + 1}",
            "value": float(matrix.flat[i]),
        }
        for i in order
    ]


def plot_profile(profile: np.ndarray, path: Path) -> None:
    n_layers, n_heads, n_cats = profile.shape
    fig, axes = plt.subplots(1, n_cats, figsize=(2.6 * n_cats, 3.2))
    for c, ax in enumerate(axes):
        ax.imshow(profile[:, :, c], cmap="Blues", vmin=0, vmax=1)
        ax.set_title(CATEGORIES[c], fontsize=11)
        ax.set_xticks(range(n_heads), range(1, n_heads + 1), fontsize=6)
        ax.set_yticks(range(n_layers), range(1, n_layers + 1), fontsize=6)
        ax.set_xlabel("head", fontsize=8)
    axes[0].set_ylabel("layer", fontsize=8)
    fig.suptitle("BETO: average attention mass per head (test sentences)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heads(encoder, sentence, heads: list[tuple[str, int, int]], path: Path) -> None:
    tokens, _, att = beto_attention(encoder, sentence.words)
    fig, axes = plt.subplots(1, len(heads), figsize=(6.2 * len(heads), 6.4))
    for ax, (title, layer, head) in zip(axes, heads, strict=True):
        ax.imshow(att[layer, head], cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(tokens)), tokens, rotation=90, fontsize=7)
        ax.set_yticks(range(len(tokens)), tokens, fontsize=7)
        ax.set_title(f"{title}: layer {layer + 1} · head {head + 1}", fontsize=10)
        ax.set_xlabel("attended (key)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    documents, _ = load_corpus(ROOT / "data" / "annotated")
    documents = [d for d in documents if is_annotated(d)]
    _, test_docs = hold_out_test(documents)
    test = [s for d in test_docs for s in d.sentences]
    saved = json.loads((ROOT / "reports" / "test_results.json").read_text())
    encoder = BetoEncoder(attentions=True)
    probe = BetoProbe.load(ROOT / "models" / "beto_probe")

    predicted = [predict_tags(encoder, probe, s) for s in test]
    pairs = [
        (p, q)
        for pred, ref in zip(predicted, saved["predictions"]["beto"], strict=True)
        for p, q in zip(pred, ref, strict=True)
    ]
    agreement = float(np.mean([p == q for p, q in pairs]))
    print(f"probe tags matching the saved test predictions: {agreement:.4f}")

    profile = head_profile(encoder, test)
    matrix = np.array(profile["profile"])  # (layers, heads, categories)
    tasa = tasa_to_percent(encoder, test)
    erasure = erasure_test(encoder, probe, test)

    summary = {c: top_heads(matrix[:, :, i]) for i, c in enumerate(CATEGORIES)}
    summary["heads_over_0.5"] = {
        c: int((matrix[:, :, i] > 0.5).sum()) for i, c in enumerate(CATEGORIES)
    }
    tasa_matrix = np.array(tasa["tasa_to_percent"])
    other_matrix = np.array(tasa["other_to_percent"])
    best_tasa = top_heads(tasa_matrix)
    for item in best_tasa:
        layer, head = (int(x) - 1 for x in item["head"][1:].split("H"))
        item["other_to_percent"] = float(other_matrix[layer, head])
    summary["tasa_to_percent"] = best_tasa

    FIG.mkdir(parents=True, exist_ok=True)
    plot_profile(matrix, FIG / "beto_head_profile.png")

    maps_file = PRIVATE / "attention_maps.json"
    if maps_file.exists():
        by_text = {s.text: s for s in test}
        picks = [("previous", 0), ("next", 2)]
        heads = []
        for name, c in picks:
            layer, head = np.unravel_index(matrix[:, :, c].argmax(), matrix.shape[:2])
            heads.append((name, int(layer), int(head)))
        layer, head = np.unravel_index(tasa_matrix.argmax(), tasa_matrix.shape)
        heads.append(("TASA -> %", int(layer), int(head)))
        (PRIVATE / "figures").mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(json.loads(maps_file.read_text()), start=1):
            if item["text"] in by_text:
                plot_heads(
                    encoder,
                    by_text[item["text"]],
                    heads,
                    PRIVATE / "figures" / f"beto_attention_{i}.png",
                )

    payload = {
        "model": encoder.name,
        "probe_agreement_with_saved_predictions": agreement,
        "head_profile": profile,
        "tasa_to_percent": tasa,
        "erasure": erasure,
        "summary": summary,
    }
    (ROOT / "reports" / "beto_attention_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )
    print(
        json.dumps(
            {"summary": summary, "erasure": erasure, "uniform_baseline": tasa["uniform_baseline"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
