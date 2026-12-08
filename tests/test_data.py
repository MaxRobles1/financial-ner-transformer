import pytest

from finner.data import LABELS, AnnotationError, make_sentence, parse_markup, tags_to_spans


def test_markup_becomes_bio_on_word_tokens() -> None:
    sentence = make_sentence(
        "d", "[Banxico|ENTIDAD] mantuvo la tasa en [7.50%|TASA] por [91 días|PLAZO]."
    )

    assert sentence.text == "Banxico mantuvo la tasa en 7.50% por 91 días."
    assert sentence.words == [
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
    assert sentence.tags == [
        "B-ENTIDAD",
        "O",
        "O",
        "O",
        "O",
        "B-TASA",
        "I-TASA",
        "O",
        "B-PLAZO",
        "I-PLAZO",
        "O",
    ]


def test_spaces_inside_brackets_are_trimmed() -> None:
    text, spans = parse_markup("en [ Bonos M |INSTR] hoy")

    assert text[spans[0].start : spans[0].end] == "Bonos M"


@pytest.mark.parametrize(
    "line",
    ["[Banxico|BANCO] subió", "[Banx|ENTIDAD]ico subió", "[Banxico|ENTIDAD subió|TASA]"],
)
def test_bad_markup_is_rejected(line: str) -> None:
    with pytest.raises(AnnotationError):
        make_sentence("d", line)


def test_footnote_brackets_are_plain_text() -> None:
    sentence = make_sentence("d", "La cartera creció [3] en [junio|PLAZO].")

    assert "[3]" in sentence.text


def test_tags_to_spans_roundtrip(sentences) -> None:
    for sentence in sentences:
        assert tags_to_spans(sentence.tokens, sentence.tags) == sorted(
            sentence.spans, key=lambda s: s.start
        )


def test_label_set_has_eleven_bio_labels() -> None:
    assert len(LABELS) == 11 and LABELS[0] == "O"
