"""Subword tokenizers for the from-scratch model and BIO label alignment.

The tokenizer is always trained on the training split only (training it on test text would
leak vocabulary, as in the Clase 10 lab). Labels live on words; when a word is split into
several subtokens:

* Option B (default): the first subtoken carries the word label, the rest are ignored (-100).
* Option A: the rest repeat the entity as I-<type> (or O), so every subtoken is trained.

In both options the word prediction is read from its first subtoken.
"""

from __future__ import annotations

from collections.abc import Iterable

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from finner.data import LABEL2ID

PAD, UNK, CLS = "<pad>", "<unk>", "<cls>"
SPECIAL_TOKENS = [PAD, UNK, CLS]  # ids 0, 1, 2
PAD_ID = 0
IGNORE_INDEX = -100


def train_tokenizer(
    word_sequences: Iterable[list[str]], kind: str = "bpe", vocab_size: int = 1000
) -> Tokenizer:
    """Train a BPE or word-level tokenizer on pre-tokenized training sentences."""
    if kind == "bpe":
        tokenizer = Tokenizer(models.BPE(unk_token=UNK))
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, show_progress=False
        )
    elif kind == "word":
        tokenizer = Tokenizer(models.WordLevel(unk_token=UNK))
        trainer = trainers.WordLevelTrainer(
            vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, show_progress=False
        )
    else:
        raise ValueError(f"unknown tokenizer kind '{kind}'")
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.train_from_iterator((" ".join(words) for words in word_sequences), trainer=trainer)
    if [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS] != [0, 1, 2]:
        raise RuntimeError("special tokens must take ids 0, 1, 2")
    return tokenizer


def encode_words(tokenizer: Tokenizer, words: list[str]) -> tuple[list[int], list[int | None]]:
    """Subtoken ids with <cls> prepended, and the word index of every subtoken (None = <cls>)."""
    encoding = tokenizer.encode(words, is_pretokenized=True, add_special_tokens=False)
    cls_id = tokenizer.token_to_id(CLS)
    return [cls_id, *encoding.ids], [None, *encoding.word_ids]


def first_subtoken_positions(word_ids: list[int | None], n_words: int) -> list[int]:
    """Position of the first subtoken of each word."""
    first = [-1] * n_words
    for position, word in enumerate(word_ids):
        if word is not None and first[word] == -1:
            first[word] = position
    if -1 in first:
        raise ValueError("a word produced no subtokens")
    return first


def align_labels(word_ids: list[int | None], tags: list[str], scheme: str = "B") -> list[int]:
    """Subtoken label ids for one sentence under Option A or B."""
    if scheme not in ("A", "B"):
        raise ValueError(f"unknown label scheme '{scheme}'")
    labels: list[int] = []
    previous = None
    for word in word_ids:
        if word is None:
            labels.append(IGNORE_INDEX)
        elif word != previous:
            labels.append(LABEL2ID[tags[word]])
        elif scheme == "B":
            labels.append(IGNORE_INDEX)
        else:
            tag = tags[word]
            labels.append(LABEL2ID["O" if tag == "O" else f"I-{tag[2:]}"])
        previous = word
    return labels
