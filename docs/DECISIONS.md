# Decisions

Each entry: decision — why — alternatives considered.

**D-001 · Question.** How much is pre-training worth with little labeled data? A
mini-Transformer trained from scratch is compared with frozen BETO features plus logistic
regression on the same Spanish financial NER task. — The comparison isolates
pre-training: same data, same labels, same evaluation.

**D-002 · Data sources.** 34 real documents published in 2022-2026 (407 sentences): press releases from
Hacienda (SHCP) and the CNBV on gob.mx, and financial news from El Financiero, Expansión and
Forbes México. — The mix gives every entity type: releases are dense in MONTO, TASA, PLAZO
and INSTR; the press adds variety of ENTIDAD. Template or generated sentences were ruled
out: they make the task trivially easy and the comparison meaningless. The download script
honours each site's robots.txt (sites that disallow automated access are not used),
identifies itself as an academic client and waits between requests. The article texts are
copyrighted, so they stay out of the repository: only their URLs (`data/sources.csv`) and
aggregate statistics (`data/manifest.json`) are published, and
`scripts/check_no_corpus_text.py` fails if any tracked file contains corpus text.

**D-003 · Annotation format.** Inline `[text|TYPE]` markup stored as character spans. —
Faster to annotate than tagging token by token, and independent of any tokenizer: changing
the pre-tokenizer never requires re-annotating. Alternatives: CoNLL columns (slow, error
prone), an annotation server (setup cost).

**D-004 · Evaluation unit.** Word-level pre-tokens (`finner.text.pretokenize`) where
"7.50%" is "7.50" + "%". Both models are scored on exactly these words with seqeval
(default mode: type and both boundaries must match). — Each model uses its own subword
tokenizer, so scoring on subtokens would not be comparable. Splitting "%" off also lets the
attention analysis ask whether TASA tokens look at "%".

**D-005 · Splits.** About 20 % of the sentences of each source kind are held out as whole
documents for the test set, which is opened once (`scripts/final_eval.py` refuses to run
twice). The rest is used for 5-fold cross-validation grouped by document, with 3 seeds per
fold; early stopping uses an inner validation split taken from each fold's training
documents. — Splitting by sentence would leak names and figures of one article into the
evaluation; one small validation set would be too noisy to rank experiments.

**D-006 · Encoder-only.** NER assigns one label per input token, so the encoder with a
per-token classifier fits directly. — The encoder-decoder of Clase 10 was considered: it
could condition each tag on the previous ones (as a CRF does), but it doubles the
parameters on a few hundred sentences, its output length is not guaranteed to match the
input, and cross-attention would complicate the attention analysis.

**D-007 · Changes to the Clase 10 model.** Classifier on every position; per-batch padding
mask (the lab used a fixed length of 8); vocabulary built from training text only with an
`<unk>` token (the lab built it from train and test); dropout 0.1; Adam with learning rate
5e-3, at least 25 and at most 100 epochs, patience 10, gradient clipping at 1.0. — With
lr 1e-3 the model underfitted: about 16 updates per epoch are not enough. The rate was
checked on a pilot run with automatically labeled data, before any real result. On the
real data (one development fold, test untouched) the picture is the same in a different
form: lr 1e-3 without early stopping memorizes the training sentences (training F1 0.97)
and generalizes worse (0.28) than lr 5e-3 with early stopping (about 0.39): the limit is
the amount of data, not the optimizer.

**D-008 · Tokenizer.** BPE trained with Hugging Face `tokenizers` on the training split only
(1,000 subtokens by default). Option B by default: only the first subtoken of a word carries
its label. — Option A, word-level vocabulary and other BPE sizes are experiments.

**D-009 · Pre-trained model.** `dccuchile/bert-base-spanish-wwm-cased` (BETO), frozen; the
`last_hidden_state` of the first WordPiece of each word feeds a multinomial logistic
regression whose C is chosen on the same inner validation split. No fine-tuning.

**D-010 · Floor.** A rule baseline (number patterns + dictionary of training entities). —
It shows how much of each model's score is surface pattern matching.

**D-011 · Attention analysis.** Hand-written attention returns every head's weights. Head
profile: average attention to previous / same / next token, `<cls>`, digits and "%".
Erasure test: for each correctly tagged entity word, hide its 3 most attended tokens (last
layer, mean over heads) from every layer, versus 3 random tokens (5 draws), and measure the
drop in the probability of the correct label.

**D-012 · Engineering scope.** Python package + scripts, uv lockfile, ruff, pytest and CI
on every push; small commits made as the work was done. No Docker, API or experiment
tracking server: the deliverable is a command-line tool, and every result is a JSON file
in `reports/`.

**D-013 · Annotation process and corpus size.** The sentences were pre-annotated with
ChatGPT following `docs/ANNOTATION_GUIDE.md` and reviewed by the author file by file.
Doubtful cases were decided by the author and recorded
as criteria (25, listed in `data/manifest.json`). The corpus was extended from 328 to 407
sentences with seven more documents before the test set was opened. — Annotating 400
sentences entirely by hand did not fit the schedule. Pre-annotation followed by review is
common practice; the cost is that some tool errors may remain and that labels may lean
toward the guide's surface patterns, which favors the rule baseline (see the README
limitations).

**D-014 · Final configuration.** The configuration with the best cross-validation micro
F1 among the mini-Transformer experiments (`bigger`) is the one trained on all
development documents and evaluated on the test set; BETO's C is chosen on the same
inner validation split. — Choosing on the test set would make its score optimistic.

**D-015 · Attention analysis of BETO.** The measurements of the mini-Transformer are
repeated on frozen BETO over the same test sentences, with [SEP] as an extra category.
In the erasure test neither [CLS] nor [SEP] is ever hidden, and the probe's predictions
are checked against the saved test predictions before measuring. Weights are drawn with
matplotlib rather than BertViz. — Clark et al. found many BERT heads attending to [SEP]
as a no-op, so mixing it into "next" would hide that pattern; hiding [SEP] would test the
input format rather than the evidence. BertViz's view is interactive and needs a
notebook, while the figures here go into the report. The probe is not retrained and the
test scores are not recomputed (D-014).
