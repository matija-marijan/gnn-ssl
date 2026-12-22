#!/usr/bin/env python
"""Paired comparison of experiments on the test sets, sample by sample (the test-set
counterpart of compare_validation.py; reporting only, never for choosing settings).

Usage:
    python scripts/compare_paired.py <reference> <experiment> [<experiment> ...] [--dataset <exp>=<dataset>]

Names are folders under experiments/ (e.g. other/<name>). Reads the per-sample CSVs through
analyze.load_per_sample and matches rows on (model, seed, test set, sample_idx); TDOA / SLF
(one run, no seed) are matched on model alone. Model x seed pairs missing from either side
are left out. Pairing needs the same test samples: the same dataset, or datasets whose test
metadata (room_dims, source_coordinates, mic_coordinates, rt60) are identical sample by
sample, e.g. a dataset and its cut1s version (DECISIONS 2026-12-21). Anything else stops the
script (use scripts/other/compare.py, unpaired). The test crops must also match: TDOA / SLF
differences within float rounding (< IDENTICAL_TOL) on the same data confirm that.

The dataset of an experiment comes from config/experiment/<name>.yaml; --dataset <exp>=<dataset>
(repeatable) sets it for experiments without one.

Writes, per experiment, under experiments/<experiment>/tables/:
    paired_vs_<reference>.csv   per model x test set x seed: mean error of both, mean per-sample
                                difference (experiment - reference) with 95 % CI, share of
                                samples with a lower error
    paired_vs_<reference>.md    per model x test set: seed mean ± std (ddof 1) of the difference,
                                95 % CI over test samples of the per-sample difference averaged
                                over seeds (test-set sampling only; seed spread is the ± std),
                                seeds with a lower mean error
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analyze import DATASETS, MODEL_LABELS, REPO, load_per_sample

GEOMETRY_KEYS = ["room_dims", "source_coordinates", "mic_coordinates", "rt60"]
NO_SEED = -1   # key for single-run baselines (seed column empty)
IDENTICAL_TOL = 1e-9   # m; reruns of TDOA / SLF on the same crops differ by ~1e-16 (float rounding)


def experiment_dataset(name, overrides):
    if name in overrides:
        return overrides[name]
    path = REPO / "config" / "experiment" / f"{Path(name).name}.yaml"
    if not path.is_file():
        raise SystemExit(f"Missing experiment config: {path} (pass --dataset {name}=<dataset>)")
    return yaml.safe_load(path.read_text())["experiment"]["dataset"]


def check_same_samples(dataset, ref_dataset):
    """Stop unless the two datasets hold the same test samples (geometry and RT60)."""
    if dataset == ref_dataset:
        return
    for split in DATASETS:
        paths = [REPO / "datasets" / d / split / "metadata.json" for d in (dataset, ref_dataset)]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise SystemExit(f"{dataset} vs {ref_dataset}: cannot check pairing, missing {missing}")
        a, b = (json.loads(p.read_text()) for p in paths)
        if len(a) != len(b):
            raise SystemExit(f"{dataset} vs {ref_dataset}: {split} has {len(a)} vs {len(b)} samples")
        for i, (sa, sb) in enumerate(zip(a, b)):
            for key in GEOMETRY_KEYS:
                if not np.allclose(np.asarray(sa[key], float), np.asarray(sb[key], float)):
                    raise SystemExit(f"{dataset} vs {ref_dataset}: {split} sample {i} differs in "
                                     f"{key}; not paired (use scripts/other/compare.py)")


def load(name, dataset):
    exp_dir = REPO / "experiments" / name
    if not exp_dir.is_dir():
        raise SystemExit(f"Missing experiment: {exp_dir}")
    results, _ = load_per_sample(exp_dir, dataset)
    # CENTER depends only on the geometry, which check_same_samples requires to be identical
    results = results[(results["metric"] == "l2") & (results["model"] != "CENTER")].copy()
    results["model"] = results["model"].astype(str)
    results["dataset"] = results["dataset"].astype(str)
    results["seed"] = results["seed"].fillna(NO_SEED).astype(int)
    return results[["model", "seed", "dataset", "sample_idx", "value"]]


def paired_rows(exp, ref):
    keys = ["model", "seed", "dataset", "sample_idx"]
    merged = exp.merge(ref, on=keys, suffixes=("", "_ref"))
    merged["diff"] = merged["value"] - merged["value_ref"]
    left_out = sorted(set(map(tuple, pd.concat([exp, ref])[["model", "seed"]].drop_duplicates().to_numpy()))
                      - set(map(tuple, merged[["model", "seed"]].drop_duplicates().to_numpy())))
    return merged, left_out


def per_seed_table(merged):
    rows = []
    for (model, split, seed), g in merged.groupby(["model", "dataset", "seed"], sort=False):
        se = g["diff"].std() / np.sqrt(len(g))
        rows.append({"model": model, "dataset": split, "seed": None if seed == NO_SEED else seed,
                     "n_pairs": len(g), "mean_exp": g["value"].mean(), "mean_ref": g["value_ref"].mean(),
                     "mean_diff": g["diff"].mean(), "ci95_low": g["diff"].mean() - 1.96 * se,
                     "ci95_high": g["diff"].mean() + 1.96 * se, "better_frac": (g["diff"] < -IDENTICAL_TOL).mean(),
                     "max_abs_diff": g["diff"].abs().max()})
    return pd.DataFrame(rows)


def fmt(values, digits=3, sign=""):
    v = pd.Series(values, dtype=float)
    return f"{v.mean():{sign}.{digits}f} ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else f"{v.iloc[0]:{sign}.{digits}f}"


def write_markdown(merged, per_seed, name, reference, left_out, path):
    n = per_seed.groupby("dataset", sort=False)["n_pairs"].first()
    lines = [f"# {name} vs {reference} (paired, test sets)", "",
             "diff = experiment − reference, per-sample L2 error (m). Means: seed mean ± std (ddof 1). "
             "95 % CI: over test samples of the per-sample diff averaged over seeds (test-set sampling "
             "only). better: share of samples with a lower error (seed mean). Samples per test set: "
             + ", ".join(f"{s} {k}" for s, k in n.items()) + ".", ""]
    if left_out:
        lines += [f"Left out (not in both): {left_out}", ""]
    lines += ["| model | test set | seeds | reference | experiment | diff | 95 % CI | better | seeds better |",
              "|---|---|---|---|---|---|---|---|---|"]
    models = [m for m in MODEL_LABELS if m in set(per_seed["model"])]
    for model in models:
        for split in DATASETS:
            g = per_seed[(per_seed["model"] == model) & (per_seed["dataset"] == split)]
            if g.empty:
                continue
            avg = merged[(merged["model"] == model) & (merged["dataset"] == split)] \
                .groupby("sample_idx")["diff"].mean()
            half = 1.96 * avg.std() / np.sqrt(len(avg))
            single = g["seed"].isna().all()
            if single and g["max_abs_diff"].iloc[0] < IDENTICAL_TOL:
                diff, ci = f"identical (max {g['max_abs_diff'].iloc[0]:.0e})", "–"
            else:
                diff, ci = fmt(g["mean_diff"], sign="+"), f"[{avg.mean() - half:+.3f}, {avg.mean() + half:+.3f}]"
            lines.append(
                f"| {MODEL_LABELS[model]} | {split} | {'–' if single else len(g)} | {fmt(g['mean_ref'])} | "
                f"{fmt(g['mean_exp'])} | {diff} | {ci} | {100 * g['better_frac'].mean():.0f} % | "
                f"{'–' if single else f'{(g.mean_diff < 0).sum()}/{len(g)}'} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reference")
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--dataset", action="append", default=[], metavar="EXP=DATASET",
                        help="dataset of an experiment without a YAML (repeatable)")
    args = parser.parse_args()
    overrides = dict(item.split("=", 1) for item in args.dataset)

    ref_dataset = experiment_dataset(args.reference, overrides)
    ref = load(args.reference, ref_dataset)
    for name in args.experiments:
        dataset = experiment_dataset(name, overrides)
        check_same_samples(dataset, ref_dataset)
        merged, left_out = paired_rows(load(name, dataset), ref)
        if merged.empty:
            raise SystemExit(f"{name} vs {args.reference}: no model x seed in both")
        if left_out:
            print(f"{name}: not in both, left out: {left_out}")
        per_seed = per_seed_table(merged)
        tables = REPO / "experiments" / name / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        stem = f"paired_vs_{Path(args.reference).name}"
        per_seed.to_csv(tables / f"{stem}.csv", index=False)
        write_markdown(merged, per_seed, name, args.reference, left_out, tables / f"{stem}.md")
        print((tables / f"{stem}.md").read_text())
        print(f"Tables: {tables / stem}.{{csv,md}}\n")


if __name__ == "__main__":
    main()
