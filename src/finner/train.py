"""Training of the from-scratch tagger: tokenizer, model, early stopping and persistence."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from seqeval.metrics import f1_score
from tokenizers import Tokenizer
from torch import nn

from finner.data import LABELS, Sentence
from finner.model import MiniTransformerTagger, count_parameters
from finner.tokenization import (
    IGNORE_INDEX,
    PAD_ID,
    align_labels,
    encode_words,
    first_subtoken_positions,
    train_tokenizer,
)


@dataclass(frozen=True)
class ModelConfig:
    """Everything that defines one run. The defaults are the Clase 10 base model."""

    d_model: int = 32
    n_heads: int = 2
    n_layers: int = 2
    d_ff: int = 64
    dropout: float = 0.1
    use_pe: bool = True
    tokenizer: str = "bpe"
    vocab_size: int = 1000
    label_scheme: str = "B"
    lr: float = 5e-3
    batch_size: int = 16
    max_epochs: int = 100
    min_epochs: int = 25
    patience: int = 10
    clip: float = 1.0
    seed: int = 13

    def with_overrides(self, **overrides: Any) -> ModelConfig:
        return replace(self, **overrides)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class Tagger:
    """A trained tokenizer + model pair that maps word lists to BIO tags."""

    def __init__(self, cfg: ModelConfig, tokenizer: Tokenizer, model: MiniTransformerTagger):
        self.cfg, self.tokenizer, self.model = cfg, tokenizer, model

    def encode(self, words: list[str], tags: list[str] | None = None) -> dict[str, list[int]]:
        ids, word_ids = encode_words(self.tokenizer, words)
        item = {"ids": ids, "first": first_subtoken_positions(word_ids, len(words))}
        if tags is not None:
            item["labels"] = align_labels(word_ids, tags, self.cfg.label_scheme)
        return item

    @torch.no_grad()
    def predict(self, word_lists: list[list[str]], batch_size: int = 64) -> list[list[str]]:
        self.model.eval()
        predictions: list[list[str]] = []
        for start in range(0, len(word_lists), batch_size):
            items = [self.encode(words) for words in word_lists[start : start + batch_size]]
            ids, _ = _pad([it["ids"] for it in items], None)
            logits, _ = self.model(ids)
            best = logits.argmax(-1)
            for row, item in enumerate(items):
                predictions.append([LABELS[int(best[row, pos])] for pos in item["first"]])
        return predictions

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": asdict(self.cfg), "labels": list(LABELS), "state": self.model.state_dict()},
            directory / "model.pt",
        )
        self.tokenizer.save(str(directory / "tokenizer.json"))

    @classmethod
    def load(cls, directory: Path) -> Tagger:
        payload = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        if list(payload["labels"]) != list(LABELS):
            raise ValueError("label set of the checkpoint does not match this code")
        cfg = ModelConfig(**payload["config"])
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        model = build_model(cfg, tokenizer.get_vocab_size())
        model.load_state_dict(payload["state"])
        model.eval()
        return cls(cfg, tokenizer, model)


def build_model(cfg: ModelConfig, n_vocab: int) -> MiniTransformerTagger:
    return MiniTransformerTagger(
        n_vocab=n_vocab,
        n_labels=len(LABELS),
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
        use_pe=cfg.use_pe,
    )


def _pad(sequences: list[list[int]], labels: list[list[int]] | None):
    length = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), length), PAD_ID, dtype=torch.long)
    for row, seq in enumerate(sequences):
        ids[row, : len(seq)] = torch.tensor(seq)
    if labels is None:
        return ids, None
    target = torch.full((len(sequences), length), IGNORE_INDEX, dtype=torch.long)
    for row, lab in enumerate(labels):
        target[row, : len(lab)] = torch.tensor(lab)
    return ids, target


def fit(
    cfg: ModelConfig,
    train: list[Sentence],
    val: list[Sentence] | None = None,
) -> tuple[Tagger, dict[str, Any]]:
    """Train tokenizer and model on `train`; early-stop on entity F1 of `val` if given."""
    set_seed(cfg.seed)
    tokenizer = train_tokenizer((s.words for s in train), cfg.tokenizer, cfg.vocab_size)
    model = build_model(cfg, tokenizer.get_vocab_size())
    tagger = Tagger(cfg, tokenizer, model)
    items = [tagger.encode(s.words, s.tags) for s in train]
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    rng = random.Random(cfg.seed)
    history: dict[str, list[float]] = {"train_loss": [], "val_f1": []}
    best_f1, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        order = list(range(len(items)))
        rng.shuffle(order)
        total, count = 0.0, 0
        for start in range(0, len(order), cfg.batch_size):
            batch = [items[i] for i in order[start : start + cfg.batch_size]]
            ids, target = _pad([b["ids"] for b in batch], [b["labels"] for b in batch])
            logits, _ = model(ids)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            optimizer.step()
            total += loss.item() * len(batch)
            count += len(batch)
        history["train_loss"].append(total / count)
        if not val:
            continue
        f1 = f1_score([s.tags for s in val], tagger.predict([s.words for s in val]))
        history["val_f1"].append(float(f1))
        if f1 > best_f1:
            best_f1, best_epoch, bad_epochs = f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience and epoch >= cfg.min_epochs:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    info = {
        "epochs_run": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "parameters": count_parameters(model),
        "vocab_size": tokenizer.get_vocab_size(),
        "history": history,
    }
    return tagger, info


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
