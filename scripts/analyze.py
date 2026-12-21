#!/usr/bin/env python
"""Tables and Fig. 2-style bar plot for one experiment.

Usage:
    python scripts/analyze.py <experiment> [--dataset <dataset>]

Reads experiments/<experiment>/{baselines,neural}/per_sample/*.csv (written by
evaluate.py); either may be missing. Adds CENTER, a trivial baseline that always predicts
the room center, from datasets/<dataset>/test_*m/metadata.json; <dataset> comes from
config/experiment/<experiment>.yaml or --dataset (older experiments), else CENTER is
skipped. Writes:
    tables/main_results.{csv,md}       per model x test set: mean (headline), median, p90 and
                                       accuracy @ ACC_THRESHOLDS of the L2 error
    tables/per_seed_means.csv          the same metrics, one row per model x test set x seed
    tables/paired_vs_baselines.csv     per-sample neural - baseline, per seed
    tables/paired_vs_baselines_summary.csv
    figures/fig2_results.png
Only the headline models in MODELS are tabulated; other models found in the
CSVs (e.g. readout ablations) are listed and ignored.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


REPO = Path(__file__).resolve().parents[1]

DATASETS = ["test_4m", "test_5m", "test_6m", "test_7m"]
DATASET_LABELS = {d: f"{d[5]} mics" for d in DATASETS}
BASELINES = ["CENTER", "TDOA", "SLF"]
NEURAL = ["GNN_GCC", "GNN_SLF", "MPNN_GCC", "MPNN_SLF", "NEURAL_SRP"]
MODELS = BASELINES + NEURAL
MODEL_LABELS = {**{m: m.replace("_", "-") for m in MODELS}, "NEURAL_SRP": "Neural-SRP"}
COLORS = {
    "CENTER": "#bdbdbd",
    "TDOA": "#8ecae6",
    "SLF": "#90be6d",
    "GNN_GCC": "#dd8452",
    "GNN_SLF": "#f4a261",
    "MPNN_GCC": "#9467bd",
    "MPNN_SLF": "#cdb4db",
    "NEURAL_SRP": "#e76f51",
}

# Per-sample error summaries (m). Each is computed per model x test set x seed; neural rows
# then report the mean and std (ddof=1) over seeds. Mean is the paper's metric; median is the
# typical error; p90 the tail (90 % of samples are below it); acc_<t>m the share of samples
# with error < t m.
ACC_THRESHOLDS = [0.5, 1.0]
METRICS = {
    "mean": "mean",
    "median": "median",
    "p90": lambda v: v.quantile(0.9),
    **{f"acc_{t:g}m": (lambda v, t=t: (v < t).mean()) for t in ACC_THRESHOLDS},
}
METRIC_TITLES = {
    "mean": "Mean L2 error (m)",
    "median": "Median L2 error (m)",
    "p90": "90th percentile of the L2 error (m)",
    **{f"acc_{t:g}m": f"Accuracy @ {t:g} m (% of samples with error < {t:g} m)"
       for t in ACC_THRESHOLDS},
}

# Exact values from Fig. 2 of Grinstein et al. (2023), read from the bar
# coordinates in the PDF vector graphics. The paper has no MPNN.
PAPER_TARGETS = {
    "TDOA": [0.932, 0.847, 0.824, 0.737],
    "SLF": [0.632, 0.363, 0.337, 0.278],
    "GNN_GCC": [0.760, 0.645, 0.548, 0.501],
    "GNN_SLF": [0.457, 0.297, 0.290, 0.259],
}


def load_per_sample(exp, dataset=None):
    dirs = [exp / "baselines" / "per_sample", exp / "neural" / "per_sample"]
    frames = []
    for directory in dirs:
        for path in sorted(directory.glob("*.csv")):
            frame = pd.read_csv(path)
            frame = frame.drop(columns=[c for c in frame.columns if c.startswith("Unnamed")])
            if "seed" not in frame:  # older baseline CSVs have no seed column
                frame["seed"] = pd.NA
            frame["source_file"] = f"{directory.parent.name}/{path.name}"
            frames.append(frame)
    if not frames:
        raise SystemExit(f"No per-sample CSVs in {dirs[0]} or {dirs[1]}")

    centre = centre_rows(dataset)
    if centre is not None:
        frames.append(centre)
    results = pd.concat(frames, ignore_index=True)
    missing = set(DATASETS) - set(results["dataset"])
    if missing:
        raise SystemExit(f"Missing test sets: {sorted(missing)}")

    ignored = sorted(set(results["model"]) - set(MODELS))
    if ignored:
        print(f"Ignored (not headline models): {ignored}")
    results = results[results["model"].isin(MODELS)].copy()
    models = [m for m in MODELS if m in set(results["model"])]

    results["dataset"] = pd.Categorical(results["dataset"], categories=DATASETS, ordered=True)
    results["model"] = pd.Categorical(results["model"], categories=models, ordered=True)
    results["seed"] = pd.to_numeric(results["seed"], errors="coerce").astype("Int64")
    return results, models


def centre_rows(dataset):
    """Per-sample error of always predicting the room center (x, y), or None if the test
    metadata is not available."""
    if dataset is None:
        print("CENTER skipped: no dataset (no experiment YAML; pass --dataset)")
        return None
    frames = []
    for split in DATASETS:
        path = REPO / "datasets" / dataset / split / "metadata.json"
        if not path.is_file():
            print(f"CENTER skipped: missing {path}")
            return None
        meta = json.loads(path.read_text())
        true = np.array([m["source_coordinates"][0][:2] for m in meta])
        centre = np.array([m["room_dims"][:2] for m in meta]) / 2
        frames.append(pd.DataFrame({
            "value": np.hypot(*(true - centre).T), "model": "CENTER", "metric": "l2",
            "dataset": split, "sample_idx": np.arange(len(meta)), "seed": pd.NA,
            "source_file": f"datasets/{dataset}/{split}/metadata.json"}))
    return pd.concat(frames, ignore_index=True)


def make_tables(results, tables):
    per_seed = (
        results.groupby(["model", "dataset", "seed"], observed=True, dropna=False)["value"]
        .agg(n="size", sample_std="std", **METRICS)
        .reset_index()
    )

    grouped = per_seed.groupby(["model", "dataset"], observed=True)
    main_results = grouped["mean"].agg(
        n_seeds="count",
        mean_error="mean",
        seed_std="std",
        min_seed_mean="min",
        max_seed_mean="max",
        median_seed_mean="median",
    ).reset_index()
    main_results = main_results.merge(
        grouped["n"].max().rename("n_per_seed").reset_index(), on=["model", "dataset"])
    main_results = main_results.merge(
        grouped["sample_std"].mean().rename("mean_sample_std").reset_index(),
        on=["model", "dataset"])
    for metric in METRICS:
        if metric == "mean":
            continue
        extra = grouped[metric].agg(["mean", "std"])
        extra.columns = [metric, f"{metric}_seed_std"]
        main_results = main_results.merge(extra.reset_index(), on=["model", "dataset"])

    main_results["paper_target"] = [
        PAPER_TARGETS[m][DATASETS.index(d)] if m in PAPER_TARGETS else np.nan
        for m, d in zip(main_results["model"], main_results["dataset"])
    ]
    main_results["ratio_to_paper"] = main_results["mean_error"] / main_results["paper_target"]
    main_results = main_results.sort_values(["model", "dataset"]).reset_index(drop=True)

    per_seed = per_seed.sort_values(["model", "dataset", "seed"], na_position="last")
    per_seed_out = per_seed.copy()
    per_seed_out["seed"] = per_seed_out["seed"].astype("object")
    per_seed_out.loc[per_seed_out["seed"].isna(), "seed"] = ""

    per_seed_out.to_csv(tables / "per_seed_means.csv", index=False)
    main_results.to_csv(tables / "main_results.csv", index=False)
    return main_results


def write_markdown(main_results, models, tables):
    n_per_set = sorted(main_results["n_per_seed"].unique())
    n_text = ", ".join(f"{n:,}" for n in n_per_set)
    neural = [m for m in models if m in NEURAL]
    n_seeds = sorted(main_results[main_results["model"].isin(neural)]["n_seeds"].unique())

    lines = [
        "# Main results",
        "",
        f"L2 localization error. Each cell is one test set with {n_text} samples.",
        "",
    ]
    if neural:
        seeds_text = "/".join(str(n) for n in n_seeds)
        lines += [
            f"Neural rows show the mean over {seeds_text} seeds of each seed's value; `±` is "
            "the standard deviation across seeds (`ddof=1`).",
            "",
        ]
    lines += [
        "Baselines are single runs. CENTER always predicts the room center (a floor every "
        "method must clearly beat).",
        "",
        "Mean is the paper's metric. Median is the typical error, p90 the tail (90 % of "
        "samples are below it), accuracy @ t m the share of samples with error < t m.",
        "",
    ]
    columns = {"mean": ("mean_error", "seed_std"),
               **{m: (m, f"{m}_seed_std") for m in METRICS if m != "mean"}}
    for metric, (value_col, std_col) in columns.items():
        percent = metric.startswith("acc_")
        scale, digits = (100, 1) if percent else (1, 3)
        lines += [
            f"## {METRIC_TITLES[metric]}",
            "",
            "| Method | 4 mics | 5 mics | 6 mics | 7 mics |",
            "|---|---:|---:|---:|---:|",
        ]
        for model in models:
            sub = main_results[main_results["model"] == model].set_index("dataset")
            cells = []
            for dataset in DATASETS:
                row = sub.loc[dataset]
                cell = f"{scale * row[value_col]:.{digits}f}"
                if model in NEURAL and row["n_seeds"] > 1:
                    cell += f" ± {scale * row[std_col]:.{digits}f}"
                cells.append(cell)
            lines.append(f"| {MODEL_LABELS[model]} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += [
        "## Paper targets (Fig. 2 mean L2 error (m), exact, from the PDF vector graphics)",
        "",
        "| Method | 4 mics | 5 mics | 6 mics | 7 mics |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in models:
        cells = [f"{v:.3f}" for v in PAPER_TARGETS[model]] if model in PAPER_TARGETS else ["—"] * 4
        lines.append(f"| {MODEL_LABELS[model]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "The paper has no MPNN or Neural-SRP models. `ratio_to_paper` is in "
        "`main_results.csv`.",
        "",
    ]
    (tables / "main_results.md").write_text("\n".join(lines))


def write_paired(results, tables):
    baselines = results[results["model"].isin(BASELINES)][
        ["model", "dataset", "sample_idx", "value"]
    ].rename(columns={"model": "baseline", "value": "baseline_value"})
    neural = results[results["model"].isin(NEURAL)][
        ["model", "seed", "dataset", "sample_idx", "value"]
    ].rename(columns={"value": "model_value"})
    if baselines.empty or neural.empty:
        return

    paired = neural.merge(baselines, on=["dataset", "sample_idx"], how="inner")
    paired["difference"] = paired["model_value"] - paired["baseline_value"]
    paired["model_better"] = paired["difference"] < 0
    paired["model"] = paired["model"].astype(str)
    paired["baseline"] = paired["baseline"].astype(str)

    paired = (
        paired.groupby(["model", "seed", "baseline", "dataset"], observed=True, dropna=False)
        .agg(
            n_pairs=("difference", "size"),
            mean_diff=("difference", "mean"),
            std_diff=("difference", "std"),
            better_frac=("model_better", "mean"),
        )
        .reset_index()
    )
    paired["se"] = paired["std_diff"] / np.sqrt(paired["n_pairs"])
    paired["ci95_low"] = paired["mean_diff"] - 1.96 * paired["se"]
    paired["ci95_high"] = paired["mean_diff"] + 1.96 * paired["se"]
    paired = paired.sort_values(["model", "baseline", "dataset", "seed"])
    paired.to_csv(tables / "paired_vs_baselines.csv", index=False)

    summary = (
        paired.groupby(["model", "baseline", "dataset"], observed=True)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_diff=("mean_diff", "mean"),
            min_seed_mean_diff=("mean_diff", "min"),
            max_seed_mean_diff=("mean_diff", "max"),
            mean_better_frac=("better_frac", "mean"),
        )
        .reset_index()
        .sort_values(["model", "baseline", "dataset"])
    )
    summary.to_csv(tables / "paired_vs_baselines_summary.csv", index=False)


def plot(main_results, models, figures):
    figure, axis = plt.subplots(figsize=(10.0, 4.8))
    x = np.arange(len(DATASETS)) * 1.2
    bars = [m for m in models if m != "CENTER"]
    width = min(0.16, 1.0 / len(bars))
    offsets = (np.arange(len(bars)) - (len(bars) - 1) / 2) * width

    # CENTER: a dashed line across each bar group instead of a bar; its value differs slightly
    # per mic count (each count has its own test set)
    if "CENTER" in models:
        sub = main_results[main_results["model"] == "CENTER"].set_index("dataset").reindex(DATASETS)
        half = len(bars) * width / 2 + 0.04
        axis.hlines(sub["mean_error"].to_numpy(float), x - half, x + half, colors="black",
                    linestyles="--", linewidth=1.0, zorder=3, label=MODEL_LABELS["CENTER"])

    for offset, model in zip(offsets, bars):
        sub = main_results[main_results["model"] == model].set_index("dataset").reindex(DATASETS)
        errors = sub["seed_std"].fillna(0.0).to_numpy(float) if model in NEURAL else None
        axis.bar(
            x + offset,
            sub["mean_error"].to_numpy(float),
            width,
            yerr=errors,
            capsize=4,
            error_kw={"elinewidth": 0.6, "capthick": 0.6},
            color=COLORS[model],
            edgecolor="black",
            linewidth=0.4,
            label=MODEL_LABELS[model],
        )

    axis.set_xticks(x, [DATASET_LABELS[d] for d in DATASETS])
    axis.set_xlabel("Number of microphones")
    axis.set_ylabel("Mean L2 error (m)")
    axis.set_title("Source localization error")
    axis.set_ylim(0, main_results["mean_error"].max() + 0.30)
    axis.grid(axis="y", linestyle=":", alpha=0.6)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    figure.tight_layout()
    figure.savefig(figures / "fig2_results.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("experiment")
    parser.add_argument("--dataset", help="test sets for CENTER (default: experiment.dataset)")
    args = parser.parse_args()
    exp = REPO / "experiments" / args.experiment
    if not exp.is_dir():
        raise SystemExit(f"Missing experiment: {exp}")
    exp_file = REPO / "config" / "experiment" / f"{args.experiment}.yaml"
    dataset = args.dataset or (
        yaml.safe_load(exp_file.read_text())["experiment"]["dataset"] if exp_file.is_file() else None)
    tables, figures = exp / "tables", exp / "figures"
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)

    results, models = load_per_sample(exp, dataset)
    main_results = make_tables(results, tables)
    write_markdown(main_results, models, tables)
    write_paired(results, tables)
    plot(main_results, models, figures)

    print(f"Loaded {len(results)} per-sample rows; models: {models}")
    print(f"Tables:  {tables}")
    print(f"Figure:  {figures / 'fig2_results.png'}")
    print()
    print((tables / "main_results.md").read_text())


if __name__ == "__main__":
    main()
