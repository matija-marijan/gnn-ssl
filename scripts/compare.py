#!/usr/bin/env python
"""Compare an experiment against a reference experiment, model by model.

Usage:
    python scripts/compare.py <experiment> <reference>
    # e.g. python scripts/compare.py paper_eyring_ismauto_h1__dftfull paper_eyring_ismauto_hrand__dftfull

Uses the headline models present in both experiments (per-sample CSVs, as in
analyze.py). Writes experiments/<experiment>/tables/vs_<reference>.{csv,md}.

The two experiments use independent datasets, so the comparison is unpaired:
    diff = mean_exp - mean_ref,  se_diff = sqrt(se_exp^2 + se_ref^2),  z = diff / se_diff
se is std / sqrt(n) over test samples for single runs (TDOA, SLF), and the
std (ddof=1) of seed-level means / sqrt(n_seeds) for multi-seed models; the
latter does not include test-set sampling error.
gap_closed = (mean_ref - mean_exp) / (mean_ref - paper), for models in the paper.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import DATASETS, MODELS, PAPER_TARGETS, REPO, load_per_sample


def stats(results):
    per_seed = (
        results.groupby(["model", "dataset", "seed"], observed=True, dropna=False)["value"]
        .agg(n="size", mean="mean")
        .reset_index()
    )
    seeds = per_seed.groupby(["model", "dataset"], observed=True).agg(
        n_seeds=("mean", "size"), seed_std=("mean", "std"), n=("n", "max"))
    samples = results.groupby(["model", "dataset"], observed=True)["value"].agg(
        mean="mean", median="median", sample_std="std")
    out = seeds.join(samples).reset_index()
    out["se"] = np.where(
        out["n_seeds"] > 1,
        out["seed_std"] / np.sqrt(out["n_seeds"]),
        out["sample_std"] / np.sqrt(out["n"]),
    )
    out["model"] = out["model"].astype(str)
    out["dataset"] = out["dataset"].astype(str)
    return out[["model", "dataset", "n_seeds", "n", "mean", "median", "se"]]


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    name, ref_name = sys.argv[1:3]
    exp, ref = REPO / "experiments" / name, REPO / "experiments" / ref_name
    for path in (exp, ref):
        if not path.is_dir():
            raise SystemExit(f"Missing experiment: {path}")

    m = stats(load_per_sample(exp)[0]).merge(
        stats(load_per_sample(ref)[0]), on=["model", "dataset"], suffixes=("_exp", "_ref"))
    if m.empty:
        raise SystemExit("No models in common")

    m["paper"] = [
        PAPER_TARGETS[r.model][DATASETS.index(r.dataset)] if r.model in PAPER_TARGETS else np.nan
        for r in m.itertuples()
    ]
    m["diff"] = m["mean_exp"] - m["mean_ref"]
    m["se_diff"] = np.sqrt(m["se_exp"] ** 2 + m["se_ref"] ** 2)
    m["z"] = m["diff"] / m["se_diff"]
    m["gap_closed"] = (m["mean_ref"] - m["mean_exp"]) / (m["mean_ref"] - m["paper"])
    m["ratio_exp_to_paper"] = m["mean_exp"] / m["paper"]

    cols = ["model", "dataset", "n_seeds_exp", "n_exp", "n_seeds_ref", "n_ref",
            "mean_ref", "mean_exp", "median_ref", "median_exp", "paper",
            "diff", "se_diff", "z", "gap_closed", "ratio_exp_to_paper"]
    m["_order"] = m["model"].map(MODELS.index)
    m = m.sort_values(["_order", "dataset"])[cols]

    tables = exp / "tables"
    tables.mkdir(exist_ok=True)
    out = tables / f"vs_{ref_name}"
    m.to_csv(out.with_suffix(".csv"), index=False)

    def fmt(v):
        if isinstance(v, float):
            return "—" if np.isnan(v) else f"{v:.3f}"
        return str(v)

    lines = [
        f"# {name} vs {ref_name}",
        "",
        "Mean/median L2 error (m). `diff` = exp − ref; `z` = diff / se_diff (unpaired: "
        "independent datasets); `gap_closed` = fraction of the ref-to-paper gap closed by exp. "
        "See `scripts/compare.py` for the SE definitions.",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in m.itertuples(index=False)]
    md = "\n".join(lines) + "\n"
    out.with_suffix(".md").write_text(md)
    print(md)
    print(f"Saved: {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
