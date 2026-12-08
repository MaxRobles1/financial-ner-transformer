"""The Clase 10 mini-Transformer encoder with one output per token.

Same architecture as the lab: embeddings scaled by sqrt(d) plus sinusoidal positions,
hand-written multi-head self-attention (so the weights of every head are available for the
attention analysis), Post-LN blocks with a ReLU feed-forward layer. Changes for NER:

* the classifier is applied to every position instead of only <cls>;
* the attention mask is per batch (dynamic padding) and can also hide extra tokens, which
  the erasure test uses;
* dropout (absent in the lab) because the corpus has only a few hundred sentences.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def sinusoidal_positions(max_len: int, d_model: int) -> torch.Tensor:
    """PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(...)."""
    position = torch.arange(max_len, dtype=torch.float32)[:, None]
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div)
    return pe


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, d); key_mask: (B, T), True = hidden key. Returns output and (B, h, T, T)."""
        batch, length, _ = x.shape

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, length, self.n_heads, self.d_k).transpose(1, 2)

        q, k, v = heads(self.w_q(x)), heads(self.w_k(x)), heads(self.w_v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        scores = scores.masked_fill(key_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(batch, length, -1)
        return self.w_o(out), weights


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.attention = MultiHeadSelfAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attended, weights = self.attention(x, key_mask)
        x = self.norm1(x + self.dropout(attended))  # Post-LN, as in Clase 10
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x, weights


class MiniTransformerTagger(nn.Module):
    def __init__(
        self,
        n_vocab: int,
        n_labels: int,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 2,
        d_ff: int = 64,
        dropout: float = 0.1,
        use_pe: bool = True,
        max_len: int = 1024,
    ) -> None:
        super().__init__()
        self.d_model, self.use_pe = d_model, use_pe
        self.embedding = nn.Embedding(n_vocab, d_model, padding_idx=0)
        self.register_buffer("pe", sinusoidal_positions(max_len, d_model), persistent=False)
        self.blocks = nn.ModuleList(
            EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.classifier = nn.Linear(d_model, n_labels)

    def forward(
        self, ids: torch.Tensor, key_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """ids: (B, T). Returns logits (B, T, n_labels) and one (B, h, T, T) map per layer."""
        if key_mask is None:
            key_mask = ids.eq(0)
        x = self.embedding(ids) * math.sqrt(self.d_model)
        if self.use_pe:
            x = x + self.pe[: ids.shape[1]]
        attentions = []
        for block in self.blocks:
            x, weights = block(x, key_mask)
            attentions.append(weights)
        return self.classifier(x), attentions


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
