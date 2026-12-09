| Experiment | Change | Params | ENTIDAD | INSTR | MONTO | TASA | PLAZO | Micro F1 |
|---|---|---|---|---|---|---|---|---|
| base | Clase 10 base | 49,451 | 0.28 | 0.23 | 0.12 | 0.57 | 0.20 | 0.366 ± 0.073 |
| bigger | d_model=64, n_heads=4, n_layers=4, d_ff=128 | 198,603 | 0.30 | 0.24 | 0.12 | 0.58 | 0.30 | 0.384 ± 0.071 |
| no_pe | use_pe=False | 49,451 | 0.30 | 0.24 | 0.08 | 0.62 | 0.18 | 0.372 ± 0.062 |
| vocab_word | tokenizer=word, vocab_size=100000 | 71,723 | 0.34 | 0.25 | 0.05 | 0.21 | 0.16 | 0.252 ± 0.067 |
| vocab_bpe500 | vocab_size=500 | 33,451 | 0.29 | 0.19 | 0.05 | 0.50 | 0.18 | 0.329 ± 0.066 |
| vocab_bpe2000 | vocab_size=2000 | 81,451 | 0.30 | 0.27 | 0.08 | 0.49 | 0.19 | 0.346 ± 0.061 |
| option_a | label_scheme=A | 49,451 | 0.28 | 0.22 | 0.10 | 0.58 | 0.12 | 0.347 ± 0.058 |
| rules | model=number patterns + training dictionary | 0 | 0.80 | 0.50 | 0.75 | 0.87 | 0.90 | 0.808 ± 0.085 |
| beto_probe | model=BETO frozen + logistic regression | 109,850,880 | 0.79 | 0.69 | 0.55 | 0.86 | 0.54 | 0.774 ± 0.065 |
