import torch

from finner.data import LABEL2ID
from finner.model import MiniTransformerTagger
from finner.tokenization import IGNORE_INDEX, align_labels, encode_words, train_tokenizer
from finner.train import ModelConfig, Tagger, fit


def test_option_a_and_b_differ_only_on_continuation_pieces() -> None:
    word_ids = [None, 0, 0, 1]
    tags = ["B-ENTIDAD", "O"]

    option_b = align_labels(word_ids, tags, "B")
    option_a = align_labels(word_ids, tags, "A")

    assert option_b == [IGNORE_INDEX, LABEL2ID["B-ENTIDAD"], IGNORE_INDEX, LABEL2ID["O"]]
    assert option_a == [IGNORE_INDEX, LABEL2ID["B-ENTIDAD"], LABEL2ID["I-ENTIDAD"], LABEL2ID["O"]]


def test_unknown_words_map_to_unk_not_error() -> None:
    tokenizer = train_tokenizer([["Banxico", "subió"]], kind="word", vocab_size=100)

    ids, word_ids = encode_words(tokenizer, ["Banxico", "Pemex"])

    assert ids[0] == tokenizer.token_to_id("<cls>")
    assert ids[2] == tokenizer.token_to_id("<unk>")
    assert word_ids == [None, 0, 1]


def test_padding_does_not_change_real_token_outputs() -> None:
    torch.manual_seed(0)
    model = MiniTransformerTagger(n_vocab=20, n_labels=11).eval()
    short = torch.tensor([[2, 5, 6]])
    padded = torch.tensor([[2, 5, 6, 0, 0]])

    out_short, _ = model(short)
    out_padded, attentions = model(padded)

    torch.testing.assert_close(out_short[0], out_padded[0, :3])
    assert attentions[0].shape == (1, 2, 5, 5)
    assert torch.all(attentions[0][..., 3:] == 0)
    torch.testing.assert_close(attentions[0].sum(-1), torch.ones(1, 2, 5))


def test_model_overfits_tiny_corpus_and_reloads(sentences, tmp_path) -> None:
    cfg = ModelConfig(max_epochs=80, patience=80, lr=5e-3, batch_size=4, vocab_size=200)

    tagger, info = fit(cfg, sentences, sentences)
    tagger.save(tmp_path)
    reloaded = Tagger.load(tmp_path)

    assert info["best_val_f1"] > 0.9
    words = [s.words for s in sentences]
    assert reloaded.predict(words) == tagger.predict(words)
