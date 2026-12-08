"""Cross-validated experiments on the development documents. The test set is never read.

For every configuration in configs/experiments.yaml the mini-Transformer is trained on each
of k folds (grouped by document) with several seeds. Early stopping uses an inner
validation split carved from the fold's training documents, so the fold being scored is
never used for any decision. Frozen BETO + logistic regression is evaluated on the same
folds and the same training documents (its C is chosen on the same inner validation split).

With --learning-curve the base model and BETO are also trained on 25/50/75/100 % of each
fold's training documents, to see how the gap changes with the amount of labeled data.

Outputs: data/split.json, reports/cv_results.json, reports/cv_table.md
Usage: uv run python scripts/run_experiments.py [--seeds 3] [--workers 8] [--learning-curve]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from finner.baseline import RuleBaseline
from finner.data import ENTITY_TYPES, Document, Sentence, is_annotated, load_corpus
from finner.evaluate import entity_report
from finner.split import grouped_folds, hold_out_test, inner_validation

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def sentences_of(documents: list[Document]) -> list[Sentence]:
    return [s for d in documents for s in d.sentences]


def subset(documents: list[Document], fraction: float, seed: int) -> list[Document]:
    if fraction >= 1.0:
        return documents
    docs = list(documents)
    random.Random(seed).shuffle(docs)
    target = fraction * len(sentences_of(docs))
    chosen, taken = [], 0
    for document in docs:
        if taken >= target:
            break
        chosen.append(document)
        taken += len(document.sentences)
    return chosen


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    import torch

    from finner.train import ModelConfig, fit

    torch.set_num_threads(1)
    start = time.perf_counter()
    cfg = ModelConfig(seed=job["seed"]).with_overrides(**job["overrides"])
    tagger, info = fit(cfg, job["train"], job["val"])
    y_pred = tagger.predict([s.words for s in job["test"]])
    return {
        "name": job["name"],
        "fold": job["fold"],
        "seed": job["seed"],
        "fraction": job["fraction"],
        "report": entity_report([s.tags for s in job["test"]], y_pred),
        "epochs_run": info["epochs_run"],
        "best_epoch": info["best_epoch"],
        "parameters": info["parameters"],
        "vocab_size": info["vocab_size"],
        "seconds": time.perf_counter() - start,
    }


def beto_fold(
    features: dict[str, Any], train: list[Sentence], val: list[Sentence], test: list[Sentence]
) -> dict[str, Any]:
    from seqeval.metrics import f1_score

    from finner.beto_probe import BetoProbe

    def feats(sents: list[Sentence]) -> list[Any]:
        return [features[s.text] for s in sents]

    best_c, best_f1 = 1.0, -1.0
    for c in (0.1, 1.0, 10.0):
        probe = BetoProbe(c=c).fit(feats(train), [s.tags for s in train])
        f1 = f1_score([s.tags for s in val], probe.predict(feats(val)))
        if f1 > best_f1:
            best_c, best_f1 = c, f1
    probe = BetoProbe(c=best_c).fit(feats(train), [s.tags for s in train])
    report = entity_report([s.tags for s in test], probe.predict(feats(test)))
    return {"report": report, "c": best_c}


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    micro = [r["report"]["micro"]["f1"] for r in runs]
    per_type = {
        t: statistics.mean(r["report"].get(t, {}).get("f1", 0.0) for r in runs)
        for t in ENTITY_TYPES
    }
    return {
        "micro_f1_mean": statistics.mean(micro),
        "micro_f1_std": statistics.stdev(micro) if len(micro) > 1 else 0.0,
        "per_type_f1": per_type,
        "runs": len(runs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", default="", help="comma-separated experiment names")
    parser.add_argument("--learning-curve", action="store_true")
    parser.add_argument("--no-beto", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "annotated")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    documents, issues = load_corpus(args.data_dir)
    if issues:
        raise SystemExit(f"{len(issues)} annotation errors: run scripts/validate_data.py")
    documents = [d for d in documents if is_annotated(d)]
    dev, test = hold_out_test(documents)
    (
        args.out_dir / "split.json"
        if args.data_dir != ROOT / "data" / "annotated"
        else ROOT / "data" / "split.json"
    ).write_text(
        json.dumps({"dev": [d.doc_id for d in dev], "test": [d.doc_id for d in test]}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    folds = grouped_folds(dev, k=args.folds)
    print(
        f"dev: {len(dev)} docs / {len(sentences_of(dev))} sentences; "
        f"test (held out, not used): {len(test)} docs / {len(sentences_of(test))} sentences"
    )

    experiments = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())
    if args.only:
        experiments = {k: v for k, v in experiments.items() if k in args.only.split(",")}

    fold_data = []
    for i, fold_test in enumerate(folds):
        fold_train = [d for j, f in enumerate(folds) if j != i for d in f]
        train_docs, val_docs = inner_validation(fold_train, seed=13 + i)
        fold_data.append((train_docs, val_docs, fold_test))

    jobs: list[dict[str, Any]] = []
    for name, overrides in experiments.items():
        fractions = FRACTIONS if (args.learning_curve and name == "base") else (1.0,)
        for fraction in fractions:
            for i, (train_docs, val_docs, fold_test) in enumerate(fold_data):
                for seed in range(13, 13 + args.seeds):
                    jobs.append(
                        {
                            "name": name,
                            "overrides": overrides or {},
                            "fold": i,
                            "seed": seed,
                            "fraction": fraction,
                            "train": sentences_of(subset(train_docs, fraction, seed=i)),
                            "val": sentences_of(val_docs),
                            "test": sentences_of(fold_test),
                        }
                    )
    print(f"running {len(jobs)} training jobs on {args.workers} workers ...")
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, result in enumerate(pool.map(run_job, jobs), start=1):
            results.append(result)
            if n % 10 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} done ({time.perf_counter() - started:.0f}s)")

    summary: dict[str, Any] = {}
    for name in experiments:
        runs = [r for r in results if r["name"] == name and r["fraction"] == 1.0]
        summary[name] = {
            **summarize(runs),
            "overrides": experiments[name] or {},
            "parameters": statistics.median(r["parameters"] for r in runs),
            "epochs_run": statistics.median(r["epochs_run"] for r in runs),
            "seconds_per_run": statistics.mean(r["seconds"] for r in runs),
        }

    rule_runs = []
    for train_docs, _, fold_test in fold_data:
        rules = RuleBaseline().fit(sentences_of(train_docs))
        test_sents = sentences_of(fold_test)
        y_pred = rules.predict([s.words for s in test_sents])
        rule_runs.append({"report": entity_report([s.tags for s in test_sents], y_pred)})
    summary["rules"] = {
        **summarize(rule_runs),
        "overrides": {"model": "number patterns + training dictionary"},
        "parameters": 0,
    }

    curve: dict[str, dict[str, float]] = {}
    if args.learning_curve:
        for fraction in FRACTIONS:
            runs = [r for r in results if r["name"] == "base" and r["fraction"] == fraction]
            curve.setdefault("mini_transformer", {})[str(fraction)] = summarize(runs)[
                "micro_f1_mean"
            ]

    if not args.no_beto:
        from finner.beto_probe import BetoEncoder, cached_features

        all_sents = sentences_of(dev)
        feats = cached_features(BetoEncoder, [s.words for s in all_sents], ROOT / "data" / "cache")
        features = {s.text: f for s, f in zip(all_sents, feats, strict=True)}
        beto_runs = []
        for fraction in FRACTIONS if args.learning_curve else (1.0,):
            for i, (train_docs, val_docs, fold_test) in enumerate(fold_data):
                out = beto_fold(
                    features,
                    sentences_of(subset(train_docs, fraction, seed=i)),
                    sentences_of(val_docs),
                    sentences_of(fold_test),
                )
                beto_runs.append({"fraction": fraction, **out})
        full = [r for r in beto_runs if r["fraction"] == 1.0]
        summary["beto_probe"] = {
            **summarize(full),
            "overrides": {"model": "BETO frozen + logistic regression"},
            "c_chosen": [r["c"] for r in full],
            "parameters": 109_850_880,
        }
        if args.learning_curve:
            for fraction in FRACTIONS:
                runs = [r for r in beto_runs if r["fraction"] == fraction]
                curve.setdefault("beto_probe", {})[str(fraction)] = summarize(runs)["micro_f1_mean"]

    payload = {
        "folds": args.folds,
        "seeds": args.seeds,
        "dev_documents": len(dev),
        "dev_sentences": len(sentences_of(dev)),
        "summary": summary,
        "learning_curve": curve,
        "wall_seconds": time.perf_counter() - started,
    }
    reports = args.out_dir
    reports.mkdir(exist_ok=True)
    (reports / "cv_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    header = "| Experiment | Change | Params | " + " | ".join(ENTITY_TYPES) + " | Micro F1 |"
    lines = [header, "|" + "---|" * (len(ENTITY_TYPES) + 4)]
    for name, row in summary.items():
        change = ", ".join(f"{k}={v}" for k, v in row["overrides"].items()) or "Clase 10 base"
        cells = " | ".join(f"{row['per_type_f1'][t]:.2f}" for t in ENTITY_TYPES)
        lines.append(
            f"| {name} | {change} | {int(row['parameters']):,} | {cells} | "
            f"{row['micro_f1_mean']:.3f} ± {row['micro_f1_std']:.3f} |"
        )
    (reports / "cv_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if curve:
        print(json.dumps(curve, indent=2))


if __name__ == "__main__":
    main()
