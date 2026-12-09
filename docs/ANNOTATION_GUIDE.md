# Annotation guide

Five entity types, BIO scheme. Annotation is done on plain-text files, one sentence per
line, with inline markup; the code turns it into BIO tags.

```
# doc: <id> | outlet: <source> | kind: institutional|press | date: <date> | url: <url>
[Banxico|ENTIDAD] mantuvo la tasa en [7.50%|TASA] por [91 días|PLAZO].
```

`scripts/validate_data.py` rejects malformed markup and entities that cut a word in half,
and warns when the same text is annotated with different types or left unannotated
elsewhere.

## Entity types

| Type | Annotate | Do not annotate (O) | Span boundaries |
|---|---|---|---|
| ENTIDAD | Named organizations in a financial context: Banxico, Banco de México, CNBV, BMV, Hacienda / SHCP, Fed, banks and issuers (BBVA México, Pemex) | People, job titles ("el gobernador"), countries, generic nouns ("los bancos") | Longest name: "Junta de Gobierno del Banco de México" is one span |
| INSTR | Securities, benchmarks and indices: Cetes, TIIE, Bonos M, Bono S, Bondes G, Udibonos, bonos, acciones, IPC, S&P 500 | Currencies on their own ("el peso", "el dólar") | No article: los [Cetes\|INSTR] |
| MONTO | Amount + scale + currency: "100 millones de pesos", "US$2,500 millones", "2 mil 500 mdp" | Percentages (TASA), non-money quantities ("300 empleos") | Includes "$" and "de pesos"; excludes "más de", "alrededor de" |
| TASA | Number + "%" or + "puntos base / porcentuales": "7.50%", "25 puntos base"; includes inflation and growth rates | The word "tasa" or "la tasa objetivo" without a number | Excludes "anual" |
| PLAZO | Durations: "28 días", "3 años", "un año" | Dates ("13 de noviembre", "2026"), "corto plazo", "el trimestre" | Without "a" / "por": a [10 años\|PLAZO] |

## General rules

* No nested or overlapping entities; the text itself is never edited.
* Sentences have 8-60 words; sentences without entities are kept (they are realistic).
* Lines that are not usable sentences (glued headlines, captions) may be deleted.
* Doubtful cases are decided on the spot and recorded as `# duda: ...` lines; they are
  collected into `data/manifest.json` as the corpus' criteria for doubtful cases.

## Simplifying decisions

* Currencies alone are O, so INSTR and MONTO do not compete for "pesos".
* "anual" stays outside TASA, and "a" / "por" stay outside PLAZO, so span boundaries are
  predictable from the number.
* "TIIE a 28 días" is INSTR + PLAZO, not a single instrument name.

## Limitation

Sentences were pre-annotated with ChatGPT following this guide and reviewed by a single
annotator (one document was annotated by hand), so inter-annotator agreement (kappa)
could not be measured. The automatic consistency checks above are the substitute;
`scripts/validate_data.py` also rejects any change to the words of the source text.
