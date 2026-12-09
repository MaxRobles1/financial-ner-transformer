import json
import subprocess
import sys
from pathlib import Path

from finner.data import make_sentence
from finner.evaluate import entity_report, error_analysis, invalid_bio_rate

ROOT = Path(__file__).resolve().parents[1]


def test_entity_report_needs_exact_boundaries() -> None:
    gold = [["B-PLAZO", "I-PLAZO", "O"]]
    pred = [["B-PLAZO", "O", "O"]]  # "182" instead of "182 días"

    report = entity_report(gold, pred)

    assert report["micro"]["f1"] == 0.0


def test_error_analysis_separates_type_and_boundary(sentences) -> None:
    sentence = make_sentence("d", "Los [Cetes|INSTR] a [182 días|PLAZO] pagaron [7.05%|TASA].")
    pred = list(sentence.tags)
    pred[1] = "B-ENTIDAD"  # Cetes: right span, wrong type
    pred[4] = "O"  # PLAZO loses "días"

    errors = error_analysis([sentence], [pred])

    assert errors["counts"] == {"type": 1, "boundary": 1}


def test_invalid_bio_rate_counts_orphan_inside_tags() -> None:
    assert invalid_bio_rate([["O", "I-TASA", "I-TASA", "B-MONTO"]]) == 0.5


def test_rule_baseline_finds_numbers_and_known_names(sentences) -> None:
    from finner.baseline import RuleBaseline

    rules = RuleBaseline().fit(sentences)
    words = ["Banxico", "colocó", "$", "500", "millones", "a", "28", "días", "al", "7", "%"]

    tags = rules.predict([words])[0]

    assert tags == [
        "B-ENTIDAD",
        "O",
        "B-MONTO",
        "I-MONTO",
        "I-MONTO",
        "O",
        "B-PLAZO",
        "I-PLAZO",
        "O",
        "B-TASA",
        "I-TASA",
    ]


def _run_cli(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "inference.py"), *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_tags_an_inline_text() -> None:
    result = _run_cli("--text", "Banxico recortó la tasa a 7.25%.", "--json")

    assert result.returncode == 0, result.stderr
    entities = json.loads(result.stdout)
    assert {"type": "TASA", "text": "7.25%"} in [
        {"type": e["type"], "text": e["text"]} for e in entities
    ]


def test_cli_interactive_mode_answers_each_line() -> None:
    result = _run_cli("--interactive", stdin="Banxico recortó la tasa a 7.25%.\n\n")

    assert result.returncode == 0, result.stderr
    assert "Models ready" in result.stdout
    assert "7.25%" in result.stdout


def test_cli_needs_exactly_one_input() -> None:
    result = _run_cli("--text", "Banxico", "--interactive")

    assert result.returncode != 0
    assert "exactly one" in result.stderr
