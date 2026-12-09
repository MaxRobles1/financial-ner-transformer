# Financial NER Transformer

Named entity recognition for Spanish financial text with five entity types: **ENTIDAD**
(organizations), **INSTR** (instruments and benchmarks), **MONTO** (amounts of money),
**TASA** (rates and percentages) and **PLAZO** (terms and durations), in the BIO scheme.

```
Banxico  subió  la  tasa  a  7.50     %       por  28       días
B-ENTIDAD O     O   O     O  B-TASA   I-TASA  O    B-PLAZO  I-PLAZO
```

The project asks **how much pre-training is worth when labeled data is scarce**. Two
models are trained and evaluated on the same few hundred annotated sentences:

1. **Mini-Transformer from scratch**: the encoder built in Clase 10 (hand-written
   multi-head attention, sinusoidal positions, Post-LN blocks), with a classifier on every
   token and a BPE tokenizer trained on the training split only.
2. **Frozen BETO + logistic regression**: `dccuchile/bert-base-spanish-wwm-cased` used as
   is (no fine-tuning); the vector of the first WordPiece of each word feeds a multinomial
   logistic regression.

## Results

Test set: 7 documents, 86 sentences and 149 entities that were never used during
development, evaluated once. Entity-level F1 (`seqeval`: type and both boundaries must match):

| Entity | Support | Rules | Mini-Transformer | BETO + LR | BETO - own |
|---|---|---|---|---|---|
| ENTIDAD | 52 | 0.771 | 0.464 | 0.857 | +0.393 |
| INSTR | 35 | 0.906 | 0.685 | 0.899 | +0.214 |
| MONTO | 10 | 1.000 | 0.176 | 0.800 | +0.624 |
| TASA | 37 | 0.862 | 0.727 | 0.947 | +0.220 |
| PLAZO | 15 | 0.929 | 0.649 | 0.867 | +0.218 |
| **micro** | **149** | **0.857** | **0.570** | **0.886** | **+0.316** |

![Test F1 per entity type](reports/figures/test_f1_by_entity.png)

| | Mini-Transformer | BETO + LR |
|---|---|---|
| Recall on entities seen in training (n=97) | 0.753 | 0.948 |
| Recall on entities never seen in training (n=52) | 0.481 | 0.846 |
| Predicted entities that start with an `I-` tag (invalid BIO) | 20.5 % | 7.0 % |
| Errors: boundary / spurious / missed / type | 37 / 30 / 11 / 3 | 10 / 8 / 3 / 0 |

**What the numbers say**

- **Pre-training wins clearly, and in every entity type.** Frozen BETO with a linear
  classifier on top beats the mini-Transformer trained from scratch by 0.32 micro F1.
  The largest gap is MONTO (+0.62): amounts such as "1,250 millones de pesos" span
  several words, and with 57 examples in the whole corpus the small model does not learn
  where they end.
- **The gap is largest on new names.** On entities never seen in training, BETO keeps a
  recall of 0.85 while the mini-Transformer falls to 0.48: what BETO learned from general
  Spanish text transfers to organizations and instruments it has not seen labeled.
- **The learning curve answers the project question.** With a quarter of the training
  documents BETO already reaches 0.55 micro F1, more than the mini-Transformer with all
  of them (0.37):

![Learning curve](reports/figures/learning_curve.png)

- **The own model's errors are mostly boundaries** (37 of 81) and spurious entities
  (30), and one in five of its predicted entities starts with `I-`: it has not learned
  the BIO grammar from this little data.
- **The rule baseline is strong** (0.857 on test, 0.808 in cross-validation). Numeric
  types follow fixed patterns, and organization names repeat across documents (97 of
  the 149 test entities also appear in training). BETO beats it on the test set but not
  in cross-validation, so on this corpus a frozen pre-trained model is roughly as good as
  careful rules, while the model trained from scratch is far below both.
- Cross-validation scores are lower than test scores for every model (mini-Transformer
  0.37 vs 0.57): the final models train on all 27 development documents instead of four
  fifths of them, and with 149 test entities (10 for MONTO) a single test score is noisy.
  Cross-validation is used to compare configurations; the test set only for the final
  comparison.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run python inference.py noticia.txt                 # mini-Transformer (default)
uv run python inference.py noticia.txt --model beto    # frozen BETO + logistic regression
uv run python inference.py noticia.txt --model both    # both, side by side
uv run python inference.py noticia.txt --json          # machine-readable output
uv run python inference.py --text "Banxico subió la tasa a 7.25%."   # inline text
uv run python inference.py --interactive --model both  # type sentences one by one
```

Interactive mode loads the models once and tags each line as it is entered (Ctrl-D or
Ctrl-C to quit), which suits a live demo with sentences supplied on the spot.

The CLI splits the text into sentences, tags every word and prints one entity per line:
type, text and sentence number. It reads BETO from the local Hugging Face cache, so the
demo needs no network. The first time, download BETO once with
`HF_HUB_OFFLINE=0 uv run python inference.py noticia.txt --model beto`.

### Local web page

```bash
uv run python web_demo.py              # both models; opens http://127.0.0.1:8000
uv run python web_demo.py --model own  # from-scratch model only, no BETO needed
```

A single page to paste text and see the entities of both models highlighted side by
side, with a table per model. It uses the standard library HTTP server and the same
`extract` function as the CLI, so both always agree; it listens on 127.0.0.1 only.
The page itself is [web/index.html](web/index.html).

## Data

34 Spanish documents published between 2022 and 2026: 407 sentences, 12,802 words and
633 entities.

| Source | Kind | Documents | Sentences |
|---|---|---|---|
| Hacienda (SHCP), press releases on gob.mx | institutional | 6 | 62 |
| CNBV, press releases on gob.mx | institutional | 3 | 32 |
| El Financiero | press | 11 | 144 |
| Expansión | press | 13 | 161 |
| Forbes México | press | 1 | 8 |

| ENTIDAD | INSTR | MONTO | TASA | PLAZO | Sentences without entities |
|---|---|---|---|---|---|
| 214 | 102 | 57 | 187 | 73 | 115 |

- **Collection.** `scripts/collect_texts.py` downloads each URL in
  [data/sources.csv](data/sources.csv), honours the site's robots.txt (sites that disallow
  automated access were not used), identifies itself as an academic client and waits
  between requests. It keeps up to 14 sentences of 8-60 words per document, in reading
  order, and never the same sentence twice.
- **The texts are not published.** They are copyrighted, so `data/raw/` and
  `data/annotated/` are git-ignored. The repository holds only the URLs, the
  statistics in [data/manifest.json](data/manifest.json) and outputs without sentence
  text; `scripts/check_no_corpus_text.py` fails if any tracked file contains a passage
  of the corpus. Error examples and attention maps that quote sentences stay in the
  ignored `reports/private/`.
- **Annotation.** Five types in the BIO scheme, following
  [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md). The sentences were pre-annotated
  with ChatGPT following that guide and reviewed by the author file by file.
  `scripts/validate_data.py` rejects malformed markup,
  spans that cut a word and any change to the source text, and warns about
  inconsistent labels. The 25 decisions on doubtful cases are listed in the manifest.
- **Splits.** Test: 7 whole documents (86 sentences), about 20 % of each source kind.
  Development: 27 documents (321 sentences) for grouped 5-fold cross-validation; the
  document lists are in [data/split.json](data/split.json).

## Method

| Step | Choice | Why |
|---|---|---|
| Evaluation unit | Words from a shared pre-tokenizer; "7.50%" is "7.50" + "%" | Both models are scored on the same words, whatever their subword tokenizer |
| Metric | Entity-level F1 with `seqeval` (type and both boundaries must match), per type and micro-averaged | Token accuracy is inflated by the majority `O` label |
| Splits | Test set of whole documents (~20 % of each source kind), opened once; 5-fold cross-validation grouped by document on the rest, 3 seeds per fold | Sentences of one article share names and figures; splitting by sentence would leak them |
| Own tokenizer | BPE (1,000 subtokens) trained with `tokenizers` on the training split; only the first subtoken of a word carries its label (Option B) | No test vocabulary leaks into the model |
| Training | Adam, lr 5e-3, batch 16, dropout 0.1, gradient clipping, early stopping on validation entity F1 (25-100 epochs, patience 10) | The Clase 10 settings underfit with ~16 updates per epoch |
| BETO probe | `last_hidden_state`, first WordPiece per word, logistic regression with C chosen on the same validation split | Measures what frozen pre-trained features already encode |
| Floor | Rule baseline: number patterns plus a dictionary of training entities | Shows how much of a score is surface pattern matching |

The full decision log, with the alternatives considered, is in
[docs/DECISIONS.md](docs/DECISIONS.md).

## Experiments

Each experiment changes one thing against `base` (the Clase 10 sizes) and is scored with
5-fold cross-validation grouped by document, 3 seeds per fold (mean micro F1 ± standard
deviation over the 15 runs; per-type columns are means). The 150 training runs take about
two minutes on a laptop CPU with 12 parallel workers.

| Experiment | Change | Params | ENTIDAD | INSTR | MONTO | TASA | PLAZO | Micro F1 |
|---|---|---|---|---|---|---|---|---|
| base | Clase 10 sizes: d=32, 2 heads, 2 layers, BPE 1,000, Option B | 49,451 | 0.28 | 0.23 | 0.12 | 0.57 | 0.20 | 0.366 ± 0.073 |
| bigger | d=64, 4 heads, 4 layers, d_ff=128 | 198,603 | 0.30 | 0.24 | 0.12 | 0.58 | 0.30 | **0.384 ± 0.071** |
| no_pe | no positional encoding | 49,451 | 0.30 | 0.24 | 0.08 | 0.62 | 0.18 | 0.372 ± 0.062 |
| vocab_word | whole-word vocabulary | 71,723 | 0.34 | 0.25 | 0.05 | 0.21 | 0.16 | 0.252 ± 0.067 |
| vocab_bpe500 | BPE with 500 subtokens | 33,451 | 0.29 | 0.19 | 0.05 | 0.50 | 0.18 | 0.329 ± 0.066 |
| vocab_bpe2000 | BPE with 2,000 subtokens | 81,451 | 0.30 | 0.27 | 0.08 | 0.49 | 0.19 | 0.346 ± 0.061 |
| option_a | every subtoken labeled (Option A) | 49,451 | 0.28 | 0.22 | 0.10 | 0.58 | 0.12 | 0.347 ± 0.058 |
| rules | number patterns + training dictionary | 0 | 0.80 | 0.50 | 0.75 | 0.87 | 0.90 | 0.808 ± 0.085 |
| beto_probe | frozen BETO + logistic regression | 109,850,880 (frozen) | 0.79 | 0.69 | 0.55 | 0.86 | 0.54 | 0.774 ± 0.065 |

- **Tokenization matters most.** A whole-word vocabulary is the worst option (0.25):
  every number and name not seen in training becomes `<unk>`, and TASA drops from 0.57
  to 0.21. BPE with 1,000 subtokens is better than 500 or 2,000.
- **Option B is slightly better than Option A** (0.366 vs 0.347), within one standard
  deviation: labeling only the first subtoken is at least as good and simpler to decode.
- **Size and positions barely matter at this scale.** Four times more parameters gain
  0.02 and removing positional encoding changes 0.01, both well inside one standard
  deviation. The limit is data, not capacity: in a diagnostic run on one fold, with a
  learning rate of 1e-3, no dropout and no early stopping, the model memorizes its
  training sentences (training F1 0.97) and scores 0.28 on the held-out documents.
- `bigger` had the best cross-validation score, so it is the configuration trained for
  the test set and saved in `models/own/`.

## Attention analysis

On the final mini-Transformer (4 layers × 4 heads), test sentences only.

![Average attention mass per head](reports/figures/head_profile.png)

- **No positional heads.** Attention to the previous, same and next token is about 0.02
  in every head, no more than an even spread over a sentence of this length would give. Clark et al. (2019) found heads in BERT
  that look at the previous or next token; this small model trained on a few hundred
  sentences did not develop them.
- **Layers 3 and 4 look at numbers.** Several heads put 0.09-0.15 of their attention on
  digit tokens (L4H1, L3H1, L3H3), against about 0.02 in layer 1.
- **TASA looks at "%".** For the 55 TASA subtokens (other than "%" itself) in test
  sentences that contain "%", head L4H1 gives 0.73 of its attention to "%", while
  non-entity tokens give it 0.01; an even spread would give 0.04. Heads L2H3 (0.45 vs 0.03) and L3H3 (0.32 vs 0.00) show the same
  specialization.
- **Erasure test.** For 212 correctly tagged entity words, hiding the 3 most attended
  tokens (from every layer) lowers the probability of the correct label by 0.20 on
  average and changes the label in 24 % of cases; hiding 3 random tokens lowers it by
  0.01 and changes 3 %. The most attended tokens hurt more than random ones in 72 % of
  cases.

**Is attention an explanation?** Jain & Wallace (2019) showed that attention weights
can be changed without changing predictions; Wiegreffe & Pinter (2019) answered that
this does not make attention meaningless and that it has to be tested. The erasure test
is such a test: here the most attended tokens matter much more than random ones, so the
maps point at evidence the model uses. But in three cases out of four the label survives
their removal, so the maps are a partial view of the decision, not a full explanation.
Maps of individual sentences are kept private because they quote the corpus.

### The same analysis on BETO

The project's extra point: repeat the analysis on the pre-trained model and compare.
`scripts/beto_attention_analysis.py` runs the same measurements on frozen BETO (12 layers
× 12 heads) over the same test sentences, and the erasure test scores the saved probe.
Before measuring, it checks that the probe reproduces the saved test predictions (it
matches on every word). BETO gets one more category, [SEP], because Clark et al. found
many BERT heads park their attention there. The project mentions BertViz, whose view is
interactive and needs a notebook; the figures here draw the same weights with matplotlib
(per-sentence maps stay private, as above).

![BETO: average attention mass per head](reports/figures/beto_head_profile.png)

| | Mini-Transformer (4 × 4 heads) | Frozen BETO (12 × 12 heads) |
|---|---|---|
| Strongest previous-token head | 0.02 | 0.97 (L4H9); 5 heads above 0.5 |
| Strongest next-token head | 0.02 | 0.97 (L6H8); 4 heads above 0.5 |
| Heads with more than 0.5 on [SEP] | (no [SEP]) | 27 of 144, all in layers 9-12 |
| Strongest head on digit tokens | 0.15 (L4H1) | 0.05 (L1H6) |
| TASA → "%", best head (non-entity tokens) | 0.73 (0.01), L4H1 | 0.37 (0.06), L7H6 |
| Erasure: label changes, top 3 vs random | 24 % vs 3 % (212 words) | 42 % vs 4 % (288 words) |
| Erasure: probability drop, top 3 vs random | 0.20 vs 0.01 | 0.41 vs 0.04 |
| Top 3 hurt more than random | 72 % of cases | 85 % of cases |

- **BETO has the heads Clark et al. describe; the mini-Transformer has none of them.**
  Its previous- and next-token heads are almost exact diagonals, and many late heads put
  most of their attention on [SEP], which Clark et al. read as a "no-op". These patterns
  come from pre-training on a large corpus, not from this task.
- **The mini-Transformer spends its few heads on task cues instead.** Its strongest heads
  look at digits and at "%", which is what a small model trained only on these sentences
  can pick up. BETO also has heads where TASA pieces look at "%", but weaker (0.37 against
  0.73) and spread over several heads. Tokens differ (BPE against WordPiece, which splits
  "6.88" into "6", ".", "88"), so the digit numbers are only roughly comparable.
- **BETO's attention passes the erasure test more clearly.** Hiding its three most
  attended pieces changes 42 % of the probe's labels against 4 % for random pieces. Its
  attention points at evidence the probe depends on more often than the mini-Transformer's
  does, but in more than half of the cases the label still survives.

## Limitations

- **One annotator, with tool pre-annotation.** Labels were pre-annotated with ChatGPT and
  reviewed by one person, so inter-annotator agreement could not be measured and some
  labels may carry tool errors. They affect both models equally, but they may favor the
  rule baseline, whose patterns follow the same guide.
- **Small test set.** 149 entities, 10 of them MONTO: per-type test scores move a lot
  with a few errors. Cross-validation gives the spread; the test set gives one number.
- **Narrow domain.** Mostly Mexican monetary policy, government debt and banking
  statistics from 2022-2026; names such as Banxico or Cetes repeat across documents.
  Other financial text (company reports, other countries) was not tested.
- **The mini-Transformer was not tuned far.** One learning rate, no CRF or constrained
  decoding (one in five of its predicted entities starts with `I-`), no data
  augmentation. The comparison asks what each approach gives with the same little data,
  not what the best possible small model would reach.
- **Reproducibility.** Code, configurations, trained models and all result files are
  public, and every run uses fixed seeds; the corpus is not, so the numbers can be
  reproduced exactly only with the same texts (their URLs are listed).

## Repository layout

```
src/finner/        library: pre-tokenizer, corpus loading, splits, tokenizers, model,
                   training, evaluation, BETO probe, rule baseline, attention analysis
                   (own model and BETO)
scripts/           collect_texts, validate_data, run_experiments, final_eval,
                   attention_analysis, beto_attention_analysis, check_no_corpus_text
configs/           experiment definitions (each changes one thing against `base`)
data/              sources.csv and manifest.json are public; raw and annotated texts are not
models/            trained mini-Transformer and BETO probe used by inference.py
reports/           cross-validation and test results, figures (no corpus text)
tests/             unit tests on invented sentences
inference.py       command-line tool
web_demo.py, web/  local web page (standard library server) over the same functions
```

## Reproducing with your own corpus

```bash
uv run python scripts/validate_data.py --write-manifest   # check the annotation files
uv run python scripts/run_experiments.py --learning-curve # cross-validation (dev documents only)
uv run python scripts/final_eval.py                       # test set, runs once
uv run python scripts/attention_analysis.py               # head profile and erasure test
uv run python scripts/beto_attention_analysis.py          # the same analysis on BETO
uv run python scripts/plot_results.py                     # learning curve and test figures
uv run ruff check . && uv run pytest                      # quality checks (also run in CI)
```

Annotation files go in `data/annotated/`, one sentence per line with inline markup
(`[Banxico|ENTIDAD] mantuvo la tasa en [7.50%|TASA]`), as described in
[docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md).

## References

- Vaswani, A. et al. (2017). Attention Is All You Need. *NeurIPS*.
- Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding. *NAACL*.
- Cañete, J. et al. (2020). Spanish Pre-Trained BERT Model and Evaluation Data.
  *PML4DC at ICLR*. Model: [dccuchile/bert-base-spanish-wwm-cased](https://huggingface.co/dccuchile/bert-base-spanish-wwm-cased).
- Ramshaw, L. & Marcus, M. (1995). Text Chunking using Transformation-Based Learning.
  *Workshop on Very Large Corpora* (BIO scheme).
- Sennrich, R., Haddow, B. & Birch, A. (2016). Neural Machine Translation of Rare Words
  with Subword Units. *ACL* (BPE).
- Peters, M. et al. (2018). Deep Contextualized Word Representations. *NAACL*
  (frozen contextual features as input to a task model).
- Clark, K. et al. (2019). What Does BERT Look At? An Analysis of BERT's Attention.
  *BlackboxNLP*.
- Jain, S. & Wallace, B. (2019). Attention is not Explanation. *NAACL*.
- Wiegreffe, S. & Pinter, Y. (2019). Attention is not not Explanation. *EMNLP*.
- Sidorov, G. *Construcción no lineal de n-gramas en la lingüística computacional*,
  chapter 5 (evaluation methodology: baselines, gold standard, cross-validation).
- Libraries: [PyTorch](https://pytorch.org/),
  [Transformers](https://github.com/huggingface/transformers) and
  [Tokenizers](https://github.com/huggingface/tokenizers) (Hugging Face),
  [scikit-learn](https://scikit-learn.org/), [seqeval](https://github.com/chakki-works/seqeval).
- Course material: Diplomado AI & LLMs for Financial Markets (ITAM), Módulo 2, Clases 2-10;
  the mini-Transformer follows the Clase 10 implementation.
- Text sources: press releases of SHCP and CNBV (gob.mx) and articles from El Financiero,
  Expansión and Forbes México; the URL of every document is in
  [data/sources.csv](data/sources.csv).
