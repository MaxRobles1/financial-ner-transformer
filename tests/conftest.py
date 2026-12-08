"""Synthetic sentences in the annotation format; tests never need the private corpus."""

from __future__ import annotations

import pytest

from finner.data import Sentence, make_sentence

LINES = [
    "[Banxico|ENTIDAD] mantuvo la tasa en [7.50%|TASA] por [91 días|PLAZO].",
    "[Hacienda|ENTIDAD] colocó [12,000 millones de pesos|MONTO] en [Bonos M|INSTR].",
    "Los [Cetes|INSTR] a [182 días|PLAZO] pagaron [7.05%|TASA].",
    "La [CNBV|ENTIDAD] publicó cifras del sector bancario.",
    "El [Bono S|INSTR] a [10 años|PLAZO] rindió [8.40%|TASA].",
    "[Pemex|ENTIDAD] busca [20,000 millones de pesos|MONTO] en la [BMV|ENTIDAD].",
]


@pytest.fixture
def sentences() -> list[Sentence]:
    return [make_sentence(f"doc{i % 3}", line) for i, line in enumerate(LINES)]
