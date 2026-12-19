#!/usr/bin/env python
"""What each test crop contains: speech or the reverberant tail after it (needs the audio).

Usage (repo root, where datasets/<dataset>/test_*m/samples/ exist):
    python scripts/crop_activity.py <experiment>

Reproduces the 0.5 s test crops of evaluate.py for the experiment's dataset and
evaluation.seed (config/evaluate.yaml + config/experiment/<experiment>.yaml): one DataLoader
worker draws one random.randint per sample in index order, after
random.seed(seed); torch.manual_seed(seed) (evaluate.py _evaluate_dataset; sydra
SydraDataset.__getitem__). Every model and baseline of that evaluation saw these crops.
Needs a seeded evaluation (evaluation.seed not null). Reads audio only: no model, no GPU.

Per test sample, averaged over mics (the dry speech lasts signal_duration_in_seconds and
reaches mic i after d_i / c):
    tail_fraction    share of the crop after the direct speech has ended at the mic
                     (only reverberant tail and noise; 0 = all speech, 1 = all tail)
    crop_level_db    mean power of the crop relative to the mean power of the speech
                     segment at that mic (dB; strongly negative = quiet crop)
    active_fraction  share of 20 ms frames in the crop within ACTIVE_DB of the loudest
                     20 ms frame of the recording
Writes experiments/<experiment>/tables/crop_activity.csv; if per-sample results exist, prints
the mean error and failure share per tail_fraction bin.
"""

import argparse
import random

import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import DataLoader

from analyze import DATASETS, REPO, load_per_sample

import sys
sys.path.insert(0, str(REPO))
from sydra.sydra.dataset import SydraDataset, _load_audio  # noqa: E402

SPEED_OF_SOUND = 343.0   # m/s (pyroomacoustics default)
FRAME_S = 0.02           # frame length for active_fraction
ACTIVE_DB = 30.0         # frame counts as active within this many dB of the loudest frame
FAIL_M = 1.0             # "fail" for the summary (as explore.py)
TAIL_BINS = [0, 0.001, 0.25, 0.5, 0.75, 1.0]


class CropProbe(SydraDataset):
    """SydraDataset with the same loading and the same random.randint call per item, but
    returning crop statistics instead of the signal."""

    def __getitem__(self, index):
        meta = self.metadata[index]
        names = sorted(p.name for p in meta["signals_dir"].iterdir())
        x = [_load_audio(meta["signals_dir"] / name, self.sr) for name in names]
        if len(x) == 1 and x[0].shape[0] > 1:
            x = x[0].unsqueeze(0)
        else:
            x = torch.stack(x, dim=0)
        x = x.reshape(-1, x.shape[-1]).numpy()  # (n_mics, n_samples)

        n = self.trim_signals_duration_in_samples
        start = random.randint(0, x.shape[1] - n)  # the draw of SydraDataset "random" mode

        sr = self.sr
        source = meta["source_coordinates"].reshape(-1, 3)[0].numpy()
        mics = meta["mic_coordinates"].reshape(-1, 3).numpy()
        arrival = np.linalg.norm(mics - source, axis=1) / SPEED_OF_SOUND  # s, per mic
        speech_s = float(meta["signal_duration_in_seconds"])

        crop_t = (start + np.arange(n)) / sr
        tail, level, active = [], [], []
        frame = int(FRAME_S * sr)
        for m in range(x.shape[0]):
            s0, s1 = arrival[m], arrival[m] + speech_s
            tail.append(np.mean(crop_t >= s1))
            speech = x[m, int(s0 * sr):int(s1 * sr)]
            crop = x[m, start:start + n]
            level.append(10 * np.log10(np.mean(crop ** 2) / np.mean(speech ** 2)))
            n_frames = x.shape[1] // frame
            power = (x[m, :n_frames * frame].reshape(n_frames, frame) ** 2).mean(axis=1)
            crop_frames = power[start // frame:(start + n) // frame]
            active.append(np.mean(10 * np.log10(crop_frames / power.max()) > -ACTIVE_DB))
        return torch.tensor([index, x.shape[1] / sr, start / sr,
                             np.mean(tail), np.mean(level), np.mean(active)],
                            dtype=torch.float64)


def probe_split(path, sr, crop_s, seed):
    dataset = CropProbe(str(path), sr, crop_s, "random")  # sydra accepts str, not PosixPath
    # As DistributedSslDataLoader in evaluate.py: shuffle off, one worker (n_workers=1).
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=1)
    random.seed(seed)
    torch.manual_seed(seed)
    rows = torch.cat([batch for batch in loader]).numpy()
    return pd.DataFrame(rows, columns=["sample_idx", "recording_s", "crop_start_s",
                                       "tail_fraction", "crop_level_db", "active_fraction"])


def summarise(crops, exp, dataset):
    try:
        results, models = load_per_sample(exp, dataset)
    except SystemExit:
        print("No per-sample results: summary skipped")
        return
    results = results[results["model"] != "CENTRE"].copy()
    results["dataset"] = results["dataset"].astype(str)
    results["model"] = results["model"].astype(str)
    errors = (results.groupby(["model", "dataset", "sample_idx"])["value"].mean()
              .unstack("model").reset_index())  # neural: mean over seeds
    table = crops.merge(errors, on=["dataset", "sample_idx"])
    model_cols = [m for m in models if m in table]
    table["all_fail"] = (table[model_cols] > FAIL_M).all(axis=1)
    table["tail_bin"] = pd.cut(table["tail_fraction"], TAIL_BINS, include_lowest=True)
    pd.set_option("display.width", 200)
    for split in DATASETS:
        t = table[table["dataset"] == split]
        out = t.groupby("tail_bin", observed=True).agg(
            share=("sample_idx", lambda s: len(s) / len(t)), all_fail=("all_fail", "mean"),
            **{m: (m, "mean") for m in model_cols})
        print(f"\n{split}: mean error (m) per tail_fraction bin; share = share of samples; "
              f"all_fail = every method > {FAIL_M:g} m")
        print(out.round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("experiment")
    args = parser.parse_args()
    exp = REPO / "experiments" / args.experiment

    with initialize_config_dir(version_base=None, config_dir=str(REPO / "config")):
        config = compose("evaluate", overrides=[f"+experiment={args.experiment}", "model=srp_phat"])
    seed = config.evaluation.seed
    if seed is None:
        raise SystemExit("evaluation.seed is null: test crops were not seeded, cannot reproduce")
    dataset = config.experiment.dataset
    sr, crop_s = config.dataset.sr, config.dataset.n_input_seconds

    frames = []
    for split in DATASETS:
        path = REPO / "datasets" / dataset / split
        print(f"{split}: {path}")
        frame = probe_split(path, sr, crop_s, seed)
        frame.insert(0, "dataset", split)
        frames.append(frame)
    crops = pd.concat(frames, ignore_index=True)
    crops["sample_idx"] = crops["sample_idx"].astype(int)

    tables = exp / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    crops.to_csv(tables / "crop_activity.csv", index=False)
    print(crops.groupby("dataset")[["recording_s", "tail_fraction", "crop_level_db",
                                    "active_fraction"]].describe().T.round(3).to_string())
    print(f"Saved: {tables / 'crop_activity.csv'}")
    summarise(crops, exp, dataset)


if __name__ == "__main__":
    main()
