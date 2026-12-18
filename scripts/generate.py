#!/usr/bin/env python
"""Generate datasets/<dataset>/ from config/sydra/sydra_<dataset>.yaml: one SYDRA run per
entry of its generation block, each split into index ranges by scripts/split_dataset.py.

    VCTK_SRC=<VCTK wav48_silence_trimmed dir> [N_JOBS=<n>] python scripts/generate.py <dataset>

A complete dataset is skipped; a partial one stops the script (remove it and re-run).
SYDRA logs: datasets/<dataset>/logs/<n>m/. N_JOBS (default 1) does not change the data.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import soundfile
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]


def run(cmd, cwd=REPO):
    if subprocess.run(cmd, cwd=cwd).returncode != 0:
        sys.exit(f"Failed: {' '.join(map(str, cmd))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", help="config/sydra/sydra_<dataset>.yaml")
    dataset = parser.parse_args().dataset
    config_file = REPO / "config" / "sydra" / f"sydra_{dataset}.yaml"
    data = REPO / "datasets" / dataset
    if not config_file.is_file():
        sys.exit(f"Missing dataset config: {config_file}")
    config = OmegaConf.load(config_file)
    splits = {name: (start, end) for entry in config.generation
              for name, (start, end) in entry.splits.items()}

    if all((data / name / "metadata.json").is_file() for name in splits):
        print(f"{data.relative_to(REPO)} complete, skipping")
        return
    if data.exists():
        sys.exit(f"Partial dataset: {data} (remove it and re-run)")
    vctk = os.environ.get("VCTK_SRC")
    if not vctk or not Path(vctk).is_dir():
        sys.exit(f"Set VCTK_SRC to the VCTK wav48_silence_trimmed dir (got {vctk!r})")
    # A stale SYDRA checkout would silently trim the signals or ignore the cut.
    sydra_code = (REPO / "sydra" / "sydra" / "generate_dataset.py").read_text()
    duration = config.get("output_duration_in_seconds")
    if "TRIM SIGNALS TO TARGET DURATION" in sydra_code or (
            duration is not None and "output_duration_in_seconds" not in sydra_code):
        sys.exit("SYDRA checkout is out of date: git submodule update --init --recursive")

    for entry in config.generation:
        raw = data / "raw" / f"{entry.n_mics}m"
        run([sys.executable, "main.py", "--config-path", str(config_file.parent),
             "--config-name", config_file.stem, "~generation",
             f"dataset_dir={raw}", f"n_samples={entry.n_samples}", f"mics.n_mics={entry.n_mics}",
             f"n_jobs={os.environ.get('N_JOBS', '1')}", f"sources.speech_signals_dir={vctk}",
             f"hydra.run.dir={data / 'logs' / f'{entry.n_mics}m'}"], cwd=REPO / "sydra")
        run([sys.executable, "scripts/split_dataset.py", "--src", str(raw), "--dst", str(data)]
            + [f"--split={name}:{start}:{end}" for name, (start, end) in entry.splits.items()])
    (data / "raw").rmdir()

    # Check the sample counts, and the recording length if the config cuts it.
    for name, (start, end) in splits.items():
        rows = json.loads((data / name / "metadata.json").read_text())
        if len(rows) != end - start:
            sys.exit(f"{name}: expected {end - start} samples, got {len(rows)}")
        if duration is not None:
            frames = round(duration * config.base_sampling_rate)
            for row in rows:
                for wav in (data / name / row["signals_dir"]).glob("*.wav"):
                    if soundfile.info(str(wav)).frames != frames:
                        sys.exit(f"{wav}: expected {frames} samples ({duration} s)")
        print(f"{name}: {len(rows)} samples" + (f", every file {duration} s" if duration else ""))


if __name__ == "__main__":
    main()
