#!/usr/bin/env python
"""Run one experiment from config/experiment/<experiment>.yaml: generate the dataset
(if missing), evaluate the baselines, train + evaluate every model x seed, analyze.
Settings come from the configs; this script only loops.

    VCTK_SRC=<VCTK dir> [N_JOBS=<n>] python scripts/run.py <experiment> [--stages generate,baselines,neural,analyze]

Finished runs (per-sample CSV present) are skipped; a partial dataset or an interrupted
training run stops the script before anything runs. Log: experiments/<name>/run.log.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict
import soundfile

REPO = Path(__file__).resolve().parents[1]
STAGES = ["generate", "baselines", "neural", "analyze"]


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


class Generation:
    """Stage generate: datasets/<dataset>/ from config/sydra/sydra_<dataset>.yaml."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.config_file = REPO / "config" / "sydra" / f"sydra_{dataset}.yaml"
        self.data = REPO / "datasets" / dataset
        if not self.config_file.is_file():
            sys.exit(f"Missing dataset config: {self.config_file}")
        self.config = OmegaConf.load(self.config_file)
        self.splits = {name: (start, end) for run in self.config.generation
                       for name, (start, end) in run.splits.items()}
        self.complete = all((self.data / n / "metadata.json").is_file() for n in self.splits)
        if not self.complete:
            self._preflight()

    def _preflight(self):
        data, config = self.data, self.config
        if data.exists():
            sys.exit(f"Partial dataset: {data} (remove it and re-run)")
        self.vctk = os.environ.get("VCTK_SRC")
        if not self.vctk or not Path(self.vctk).is_dir():
            sys.exit(f"Set VCTK_SRC to the VCTK wav48_silence_trimmed dir (got {self.vctk!r})")
        # A stale SYDRA checkout would silently trim signals or ignore the cut.
        sydra_code = (REPO / "sydra" / "sydra" / "generate_dataset.py").read_text()
        if "TRIM SIGNALS TO TARGET DURATION" in sydra_code or (
                config.get("output_duration_in_seconds") is not None
                and "output_duration_in_seconds" not in sydra_code):
            sys.exit("SYDRA checkout is out of date: git submodule update --init --recursive")

    def run(self, log, call):
        if self.complete:
            log(f"SKIP generate: {self.data.relative_to(REPO)} complete")
            return
        data, config, config_file, vctk, dataset = (
            self.data, self.config, self.config_file, self.vctk, self.dataset)
        runs, splits = config.generation, self.splits
        for run in runs:
            raw, logs = data / "raw" / f"{run.n_mics}m", data / "logs" / f"{run.n_mics}m"
            call([sys.executable, "main.py", "--config-path", str(config_file.parent),
                  "--config-name", config_file.stem, "~generation",
                  f"dataset_dir={raw}", f"n_samples={run.n_samples}", f"mics.n_mics={run.n_mics}",
                  f"n_jobs={os.environ.get('N_JOBS', '1')}", f"sources.speech_signals_dir={vctk}",
                  f"hydra.run.dir={logs}"],
                 logs / "generate_console.log", f"generate {dataset} {run.n_mics} mics",
                 cwd=REPO / "sydra")
        for run in runs:
            call([sys.executable, "scripts/split_dataset.py", "--src", str(data / "raw" / f"{run.n_mics}m"),
                  "--dst", str(data)] + [f"--split={n}:{a}:{b}" for n, (a, b) in run.splits.items()],
                 data / "logs" / "split_console.log", f"split {run.n_mics} mics")
        (data / "raw").rmdir()

        duration = config.get("output_duration_in_seconds")
        for name, (start, end) in splits.items():
            rows = json.loads((data / name / "metadata.json").read_text())
            if len(rows) != end - start:
                sys.exit(f"{name}: expected {end - start} samples, got {len(rows)}")
            if duration is not None:
                want = round(duration * config.base_sampling_rate)
                for row in rows:
                    for wav in (data / name / row["signals_dir"]).glob("*.wav"):
                        if soundfile.info(str(wav)).frames != want:
                            sys.exit(f"{wav}: expected {want} samples ({duration} s)")
            log(f"     {name}: {len(rows)} samples" + (f", all files {duration} s" if duration else ""))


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

    # Compose every call first, so config errors stop before any run.
    baselines = [Run("evaluate", [e, f"model={b}"]) for b in exp.baselines] \
        if "baselines" in stages else []
    neural = [(Run("train", [e, f"model={m}", f"training.seed={s}"]),
               Run("evaluate", [e, f"model={m}", f"training.seed={s}"]))
              for m in exp.models for s in exp.seeds] if "neural" in stages else []
    def check_splits():
        missing = sorted({p for r in baselines + [r for pair in neural for r in pair]
                          for p in r.splits if not Path(p, "metadata.json").is_file()})
        if missing:
            sys.exit("Missing dataset splits:\n  " + "\n  ".join(missing))

    generation = Generation(exp.dataset) if "generate" in stages else None
    if generation is None:
        check_splits()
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

    def call(cmd, console_log, label, cwd=REPO):
        log(f"RUN  {label}")
        console_log.parent.mkdir(parents=True, exist_ok=True)
        with open(console_log, "a") as f:
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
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
    log(f"=== {exp.name}: dataset {exp.dataset}, stages {stages}, baselines {list(exp.baselines)}, "
        f"models {list(exp.models)}, seeds {list(exp.seeds)}, WANDB_MODE={os.environ['WANDB_MODE']}")
    log(f"git {git('rev-parse', '--short', 'HEAD')}{dirty}")
    for line in git("submodule", "status", "--recursive").splitlines():
        log(f"    {line}")

    if generation is not None:
        generation.run(log, call)
        check_splits()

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
