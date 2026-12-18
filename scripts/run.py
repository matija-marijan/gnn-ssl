#!/usr/bin/env python
"""Run one experiment: classical baselines, training + evaluation of every model x seed,
analysis. This script only loops; every setting and path comes from the configs.

Usage (from the repo root, inside tmux):
    python scripts/run.py <experiment> [--stages baselines,neural,analyze]

<experiment> is config/experiment/<experiment>.yaml; its experiment.baselines,
experiment.models and experiment.seeds are looped over. Each run is a separate
train.py / evaluate.py process:
    python evaluate.py +experiment=<e> model=<baseline>
    python train.py    +experiment=<e> model=<model> training.seed=<s>
    python evaluate.py +experiment=<e> model=<model> training.seed=<s>
    python scripts/analyze.py <experiment.name>

Re-running is safe: a run whose per-sample CSV exists is skipped. A training run
directory without its CSV (an interrupted run) stops the script before anything
runs; remove that directory and re-run. Before any run, every call's config is
composed and the dataset splits are checked.

Logs: experiments/<name>/run.log (appended: calls, skips, git commit and submodule
state); each call's console output goes to <run dir>/{train,evaluate}_console.log.
Dataset generation is separate: scripts/generate_dataset.sh.
Env: WANDB_MODE (default offline), passed to train.py.
"""

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict

REPO = Path(__file__).resolve().parents[1]
STAGES = ["baselines", "neural", "analyze"]


class Run:
    """One train.py / evaluate.py call, with the paths its config resolves to."""

    def __init__(self, entry, overrides):
        self.entry, self.overrides = entry, overrides
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(REPO / "config"), version_base="1.1"):
            cfg = compose(config_name=entry, overrides=overrides, return_hydra_config=True)
        with open_dict(cfg):
            cfg.hydra.runtime.cwd = str(REPO)  # ${hydra:runtime.cwd} in the entry configs
        HydraConfig.instance().set_config(cfg)
        self.run_dir = REPO / cfg.hydra.run.dir
        if entry == "train":
            paths = cfg.inputs_train.dataset_paths
            self.splits = [p for key in paths for p in (paths[key] or [])]
        else:
            self.splits = list(cfg.inputs_eval.dataset_paths.values())
            self.csv = Path(cfg.evaluation.per_sample_csv)
        self.label = f"{entry} " + " ".join(o for o in overrides if not o.startswith("+experiment"))

    def command(self):
        return [sys.executable, f"{self.entry}.py"] + self.overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("experiment", help="config/experiment/<experiment>.yaml")
    parser.add_argument("--stages", default=",".join(STAGES),
                        help=f"comma-separated subset of {','.join(STAGES)}")
    args = parser.parse_args()
    stages = args.stages.split(",")
    unknown = set(stages) - set(STAGES)
    if unknown:
        sys.exit(f"Unknown stage(s): {', '.join(sorted(unknown))}")

    exp_file = REPO / "config" / "experiment" / f"{args.experiment}.yaml"
    if not exp_file.is_file():
        sys.exit(f"Missing experiment config: {exp_file}")
    exp = OmegaConf.load(exp_file).experiment
    e = f"+experiment={args.experiment}"

    # Compose every call first: config errors and missing data stop before any run.
    baselines = [Run("evaluate", [e, f"model={b}"]) for b in exp.baselines] \
        if "baselines" in stages else []
    neural = [(Run("train", [e, f"model={m}", f"training.seed={s}"]),
               Run("evaluate", [e, f"model={m}", f"training.seed={s}"]))
              for m in exp.models for s in exp.seeds] if "neural" in stages else []
    missing = sorted({p for r in baselines + [r for pair in neural for r in pair]
                      for p in r.splits if not Path(p, "metadata.json").is_file()})
    if missing:
        sys.exit("Missing dataset splits:\n  " + "\n  ".join(missing))
    partial = [str(t.run_dir) for t, ev in neural if not ev.csv.is_file() and t.run_dir.exists()]
    if partial:
        sys.exit("Interrupted runs (training dir without a per-sample CSV); remove them "
                 "and re-run:\n  " + "\n  ".join(partial))

    out = REPO / "experiments" / exp.name
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "run.log", "a")

    def log(msg):
        line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    def call(cmd, console_log, label):
        log(f"RUN  {label}")
        console_log.parent.mkdir(parents=True, exist_ok=True)
        with open(console_log, "a") as f:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                f.write(line)
        if proc.wait() != 0:
            log(f"FAILED ({proc.returncode}) {label}; console log: {console_log}")
            sys.exit(1)

    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.update(HYDRA_FULL_ERROR="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True,
                                    text=True).stdout.strip()
    dirty = " (dirty)" if git("status", "--porcelain", "--untracked-files=no") else ""
    log(f"=== {exp.name}: stages {stages}, baselines {list(exp.baselines)}, "
        f"models {list(exp.models)}, seeds {list(exp.seeds)}, WANDB_MODE={os.environ['WANDB_MODE']}")
    log(f"git {git('rev-parse', '--short', 'HEAD')}{dirty}")
    for line in git("submodule", "status", "--recursive").splitlines():
        log(f"    {line}")

    for r in baselines:
        if r.csv.is_file():
            log(f"SKIP {r.label}: {r.csv.relative_to(REPO)} exists")
            continue
        call(r.command(), r.run_dir / "evaluate_console.log", r.label)

    for t, ev in neural:
        if ev.csv.is_file():
            log(f"SKIP {t.label}: {ev.csv.relative_to(REPO)} exists")
            continue
        call(t.command(), t.run_dir / "train_console.log", t.label)
        call(ev.command(), ev.run_dir / "evaluate_console.log", ev.label)
        if not ev.csv.is_file():
            log(f"FAILED {ev.label}: no {ev.csv}")
            sys.exit(1)

    if "analyze" in stages:
        call([sys.executable, "scripts/analyze.py", exp.name], out / "analyze_console.log",
             f"analyze {exp.name}")
    log(f"=== {exp.name} done")


if __name__ == "__main__":
    main()
