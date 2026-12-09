"""Train the final models on the development documents and score them once on the test set.

The from-scratch configuration is the best one by cross-validated micro F1
(reports/cv_results.json), unless --config names another. Both models train on the same
documents and early-stop / choose C on the same inner validation split. The test set is
opened here and only here: the script refuses to overwrite existing test results unless
--force is given, so the reported numbers are the first and only look at the test data.

Outputs: models/own/, models/beto_probe/, reports/test_results.json, reports/test_table.md
(public, no corpus text) and reports/private/test_errors.md (examples quoting sentences)
Usage: uv run python scripts/final_eval.py [--config NAME] [--force]
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml
from seqeval.metrics import f1_score

from finner.baseline import RuleBaseline
from finner.beto_probe import BETO_NAME, BetoEncoder, BetoProbe, cached_features
from finner.data import ENTITY_TYPES, is_annotated, load_corpus
from finner.evaluate import entity_report, error_analysis, seen_unseen_recall
from finner.split import hold_out_test, inner_validation
from finner.train import ModelConfig, fit

ROOT = Path(__file__).resolve().parents[1]


def best_cv_config() -> str:
    """The mini-Transformer configuration with the best cross-validation micro F1."""
    summary = json.loads((ROOT / "reports" / "cv_results.json").read_text())["summary"]
    configs = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())
    own = {k: v for k, v in summary.items() if k in configs}  # not the rules or BETO rows
    return max(own, key=lambda k: own[k]["micro_f1_mean"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="auto")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_json = ROOT / "reports" / "test_results.json"
    if out_json.exists() and not args.force:
        raise SystemExit("test results already exist; the test set is scored only once")

    documents, issues = load_corpus(ROOT / "data" / "annotated")
    if issues:
        raise SystemExit(f"{len(issues)} annotation errors: run scripts/validate_data.py")
    documents = [d for d in documents if is_annotated(d)]
    dev, test = hold_out_test(documents)
    split = json.loads((ROOT / "data" / "split.json").read_text())
    if split["test"] != [d.doc_id for d in test]:
        raise SystemExit("test documents differ from data/split.json used in cross-validation")
    train_docs, val_docs = inner_validation(dev)
    train = [s for d in train_docs for s in d.sentences]
    val = [s for d in val_docs for s in d.sentences]
    test_sents = [s for d in test for s in d.sentences]

    name = best_cv_config() if args.config == "auto" else args.config
    overrides = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())[name] or {}
    cfg = ModelConfig().with_overrides(**overrides)
    tagger, info = fit(cfg, train, val)
    tagger.save(ROOT / "models" / "own")
    own_pred = tagger.predict([s.words for s in test_sents])

    every = train + val + test_sents
    feats = cached_features(BetoEncoder, [s.words for s in every], ROOT / "data" / "cache")
    by_text = {s.text: f for s, f in zip(every, feats, strict=True)}

    def f(sents):
        return [by_text[s.text] for s in sents]

    best_c, best_f1 = 1.0, -1.0
    for c in (0.1, 1.0, 10.0):
        probe = BetoProbe(c=c).fit(f(train), [s.tags for s in train])
        score = f1_score([s.tags for s in val], probe.predict(f(val)))
        if score > best_f1:
            best_c, best_f1 = c, score
    probe = BetoProbe(c=best_c).fit(f(train), [s.tags for s in train])
    probe.save(ROOT / "models" / "beto_probe")
    beto_pred = probe.predict(f(test_sents))

    rules_pred = RuleBaseline().fit(train).predict([s.words for s in test_sents])
    gold = [s.tags for s in test_sents]
    results = {
        "opened_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "test_documents": [d.doc_id for d in test],
        "test_sentences": len(test_sents),
        "train_sentences": len(train),
        "val_sentences": len(val),
        "own": {
            "config_name": name,
            "config": cfg.__dict__,
            "training": {k: v for k, v in info.items() if k != "history"},
            "history": info["history"],
            "report": entity_report(gold, own_pred),
            "seen_unseen": seen_unseen_recall(train + val, test_sents, own_pred),
            "errors": error_analysis(test_sents, own_pred),
        },
        "beto": {
            "model": BETO_NAME,
            "c": best_c,
            "report": entity_report(gold, beto_pred),
            "seen_unseen": seen_unseen_recall(train + val, test_sents, beto_pred),
            "errors": error_analysis(test_sents, beto_pred),
        },
        "rules": {"report": entity_report(gold, rules_pred)},
        "predictions": {
            "own": own_pred,
            "beto": beto_pred,
        },
    }
    private = ROOT / "reports" / "private"
    private.mkdir(parents=True, exist_ok=True)
    (private / "test_errors.json").write_text(
        json.dumps({m: results[m]["errors"] for m in ("own", "beto")}, indent=2, ensure_ascii=False)
        + "\n"
    )
    public = json.loads(json.dumps(results))
    for model in ("own", "beto"):
        public[model]["errors"] = {"counts": results[model]["errors"]["counts"]}
    out_json.write_text(json.dumps(public, indent=2, ensure_ascii=False) + "\n")

    rows = [
        "| Entity | Support | Rules F1 | Mini-Transformer F1 | BETO + LR F1 | BETO - own |",
        "|---|---|---|---|---|---|",
    ]
    for key in (*ENTITY_TYPES, "micro"):
        own = results["own"]["report"].get(key, {"f1": 0.0, "support": 0})
        beto = results["beto"]["report"].get(key, {"f1": 0.0, "support": 0})
        rule = results["rules"]["report"].get(key, {"f1": 0.0})
        rows.append(
            f"| {key} | {beto['support']} | {rule['f1']:.3f} | {own['f1']:.3f} | "
            f"{beto['f1']:.3f} | {beto['f1'] - own['f1']:+.3f} |"
        )
    for model in ("own", "beto"):
        su = results[model]["seen_unseen"]
        rows.append(
            f"\n{model}: recall on seen entities {su['seen']['recall']:.3f} "
            f"(n={su['seen']['entities']}), unseen {su['unseen']['recall']:.3f} "
            f"(n={su['unseen']['entities']}); invalid BIO "
            f"{results[model]['report']['invalid_bio_rate']:.3f}"
        )
    (ROOT / "reports" / "test_table.md").write_text("\n".join(rows) + "\n")

    lines = ["# Error analysis on the test set", ""]
    for model in ("own", "beto"):
        errors = results[model]["errors"]
        lines += [f"## {model}", "", f"Counts: {errors['counts']}", ""]
        for kind, examples in errors["examples"].items():
            lines.append(f"### {kind}")
            for ex in examples[:4]:
                lines.append(f"- gold: {ex['gold']} | predicted: {ex['predicted']}")
                lines.append(f"  > {ex['sentence']}")
            lines.append("")
    (private / "test_errors.md").write_text("\n".join(lines) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
