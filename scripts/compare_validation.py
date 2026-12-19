#!/usr/bin/env python
"""Compare experiments on validation localisation error, for choosing a hyperparameter
(e.g. target sigma) without looking at the test sets.

Usage:
    python scripts/compare_validation.py <reference> <experiment> [<experiment> ...] [--show <key>]

Reads experiments/<name>/neural/per_sample_val/*.csv, written by
    python evaluate.py --config-name evaluate_val +experiment=<name> model=<m> training.seed=<s>
(config/evaluate_val.yaml). Only model x seed pairs present in every experiment are used, so
each row compares the same seeds. Paired differences match samples on (split, sample_idx):
valid because every experiment must use the same dataset (experiment.dataset) and the
seeded validation crops of evaluate.yaml are identical across experiments.

--show <key> (repeatable) adds a column with a resolved config value per experiment, read
from the eval runs' .hydra/config.yaml (e.g. --show targets.sigma); runs must agree.

Writes, under experiments/<reference>/tables/:
    validation_comparison.csv          per experiment x model x split x seed: metrics of
                                       analyze.METRICS (mean, median, p90, acc @ ACC_THRESHOLDS)
    validation_paired.csv              per experiment x model x split x seed: mean per-sample
                                       difference (experiment - reference) with 95 % CI
    validation_comparison.md           metrics as seed mean ± std (ddof 1), paired differences
Splits are the ones in the CSVs (val_5m, val_7m) plus "pooled" (both together).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analyze import METRICS, MODEL_LABELS, REPO

POOLED = "pooled"


def experiment_dataset(name):
    path = REPO / "config" / "experiment" / f"{name}.yaml"
    if not path.is_file():
        raise SystemExit(f"Missing experiment config: {path}")
    return yaml.safe_load(path.read_text())["experiment"]["dataset"]


def load_validation(exp_dir):
    directory = exp_dir / "neural" / "per_sample_val"
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise SystemExit(f"No validation CSVs in {directory} (run evaluate.py --config-name evaluate_val)")
    frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    frame = frame[frame["metric"] == "l2"]
    pooled = frame.copy()
    pooled["dataset"] = POOLED
    return pd.concat([frame, pooled], ignore_index=True)


def resolved_value(exp_dir, key):
    """The value of a dotted config key in every eval run of exp_dir; must be unique."""
    values = set()
    for cfg in (exp_dir / "neural" / "eval").glob("*/seed*_val/.hydra/config.yaml"):
        node = yaml.safe_load(cfg.read_text())
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        values.add(repr(node))
    if len(values) != 1:
        raise SystemExit(f"{exp_dir.name}: {key} is {sorted(values) or 'not found'} across runs")
    return values.pop()


def common_runs(results):
    """Model x seed pairs present in every experiment."""
    sets = [set(map(tuple, g[["model", "seed"]].drop_duplicates().to_numpy()))
            for _, g in results.groupby("experiment")]
    return set.intersection(*sets)


def metric_table(results):
    rows = []
    for (exp, model, split, seed), g in results.groupby(
            ["experiment", "model", "dataset", "seed"], sort=False):
        row = {"experiment": exp, "model": model, "dataset": split, "seed": seed, "n": len(g)}
        row.update({name: g["value"].agg(f) for name, f in METRICS.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_table(results, reference):
    ref = results[results["experiment"] == reference][["model", "seed", "dataset", "sample_idx", "value"]]
    rows = []
    for exp, g in results[results["experiment"] != reference].groupby("experiment", sort=False):
        merged = g.merge(ref, on=["model", "seed", "dataset", "sample_idx"], suffixes=("", "_ref"))
        for (model, split, seed), m in merged.groupby(["model", "dataset", "seed"], sort=False):
            diff = m["value"] - m["value_ref"]
            se = diff.std() / np.sqrt(len(diff))
            rows.append({"experiment": exp, "model": model, "dataset": split, "seed": seed,
                         "n_pairs": len(diff), "mean_diff": diff.mean(),
                         "ci95_low": diff.mean() - 1.96 * se, "ci95_high": diff.mean() + 1.96 * se,
                         "better_frac": (diff < 0).mean()})
    return pd.DataFrame(rows)


def fmt(values, scale=1.0, digits=3):
    v = values * scale
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else f"{v.iloc[0]:.{digits}f}"


def write_markdown(metrics, paired, shown, reference, path):
    lines = [f"# Validation comparison (reference: {reference})", "",
             "Seed mean ± std (ddof 1); accuracies in %. Samples per split and seed: "
             + ", ".join(f"{s} {n}" for s, n in metrics.groupby("dataset", sort=False)["n"].first().items()),
             ""]
    show_cols = list(shown.columns)
    header = ["experiment", *show_cols, "model", "split", "seeds", *METRICS]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for (exp, model, split), g in metrics.groupby(["experiment", "model", "dataset"], sort=False):
        cells = [exp, *[str(shown.loc[exp, c]) for c in show_cols], MODEL_LABELS.get(model, model),
                 split, str(g["seed"].nunique())]
        cells += [fmt(g[name], 100, 1) if name.startswith("acc") else fmt(g[name]) for name in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    if not paired.empty:
        lines += ["", "Paired: per-sample error (experiment − reference), mean over seeds ± seed std;"
                  " per-seed range; seeds with a lower mean error than the reference.", "",
                  "| experiment | model | split | mean diff (m) | seed range | seeds better |",
                  "|---|---|---|---|---|---|"]
        for (exp, model, split), g in paired.groupby(["experiment", "model", "dataset"], sort=False):
            lines.append(f"| {exp} | {MODEL_LABELS.get(model, model)} | {split} | {fmt(g['mean_diff'])} | "
                         f"{g['mean_diff'].min():+.3f} … {g['mean_diff'].max():+.3f} | "
                         f"{(g['mean_diff'] < 0).sum()}/{len(g)} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reference")
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--show", action="append", default=[], metavar="KEY",
                        help="dotted config key to tabulate per experiment (repeatable)")
    args = parser.parse_args()
    names = [args.reference, *args.experiments]

    datasets = {n: experiment_dataset(n) for n in names}
    if len(set(datasets.values())) != 1:
        raise SystemExit(f"Experiments use different datasets, samples cannot be paired: {datasets}")

    frames = []
    for name in names:
        exp_dir = REPO / "experiments" / name
        frame = load_validation(exp_dir)
        frame["experiment"] = name
        frames.append(frame)
    results = pd.concat(frames, ignore_index=True)

    runs = common_runs(results)
    if not runs:
        raise SystemExit("No model x seed pair is present in every experiment")
    dropped = sorted(set(map(tuple, results[["experiment", "model", "seed"]].drop_duplicates().to_numpy()))
                     - {(e, m, s) for e in names for m, s in runs})
    if dropped:
        print(f"Not in every experiment, left out: {dropped}")
    keep = results[["model", "seed"]].apply(tuple, axis=1).isin(runs)
    results = results[keep]

    shown = pd.DataFrame(
        {key: [resolved_value(REPO / "experiments" / n, key) for n in names] for key in args.show},
        index=names)

    metrics = metric_table(results)
    paired = paired_table(results, args.reference)
    tables = REPO / "experiments" / args.reference / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(tables / "validation_comparison.csv", index=False)
    paired.to_csv(tables / "validation_paired.csv", index=False)
    write_markdown(metrics, paired, shown, args.reference, tables / "validation_comparison.md")
    print((tables / "validation_comparison.md").read_text())
    print(f"Tables: {tables}")


if __name__ == "__main__":
    main()
