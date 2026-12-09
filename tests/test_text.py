from finner.text import pretokenize, split_sentences


def test_pretokenize_splits_symbols_but_keeps_numbers() -> None:
    tokens = [t.text for t in pretokenize("Banxico mantuvo la tasa en 7.50% por 91 días.")]

    assert tokens == [
        "Banxico",
        "mantuvo",
        "la",
        "tasa",
        "en",
        "7.50",
        "%",
        "por",
        "91",
        "días",
        ".",
    ]


def test_pretokenize_keeps_offsets() -> None:
    text = "Colocó US$2,500 millones"

    tokens = pretokenize(text)

    assert [t.text for t in tokens] == ["Colocó", "US", "$", "2,500", "millones"]
    assert all(text[t.start : t.end] == t.text for t in tokens)


def test_pretokenize_skips_invisible_characters() -> None:
    tokens = [t.text for t in pretokenize("La CNBV\u200b publicó\u00ad datos.")]

    assert tokens == ["La", "CNBV", "publicó", "datos", "."]


def test_split_sentences_respects_abbreviations() -> None:
    text = "El H. Congreso aprobó el techo. Hacienda colocó bonos. La tasa quedó en 6.25%."

    assert split_sentences(text) == [
        "El H. Congreso aprobó el techo.",
        "Hacienda colocó bonos.",
        "La tasa quedó en 6.25%.",
    ]
