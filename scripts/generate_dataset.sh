#!/usr/bin/env bash
# Generate a dataset with the fork SYDRA from config/<CONFIG>.yaml
# or config/sydra/<CONFIG>.yaml (the 2x2x2 grid + anechoic/reflectivity cells).
#
# Usage:
#   CONFIG=sydra_paper_eyring_ism17_hrand VCTK_SRC=<VCTK wav48_silence_trimmed dir> \
#     bash scripts/generate_dataset.sh
#
# Output: datasets/<CONFIG without "sydra_">/ with the splits in SPLITS below,
# plus logs/<n>m/ (Hydra: resolved config + main.log) per generation run.
# Refuses to overwrite an existing dataset. Names and values: docs/SPEC.md.
#
# Env:
#   CONFIG     required, a sydra_*.yaml name (without .yaml) in config/ or config/sydra/
#   VCTK_SRC   required, VCTK wav48_silence_trimmed dir
#   N_JOBS     parallel SYDRA workers, default 1. The dataset is identical for any
#              value (per-sample seeding in fork SYDRA); only speed and RAM change.
#   CONDA_ENV  default gnn-ssl
set -Eeuo pipefail

# --- Splits (paper sizes) ---------------------------------------------------
# One line per SYDRA run: "<n_mics> <n_samples> <split>:<start>:<end> ...".
# Ranges are end-exclusive and must cover 0..n_samples exactly once.
# For a smaller dataset, edit these lines (or use a copy under local/).
SPLITS=(
  "5 12500 train_5m:0:7500 val_5m:7500:10000 test_5m:10000:12500"
  "7 12500 train_7m:0:7500 val_7m:7500:10000 test_7m:10000:12500"
  "4 2500 test_4m:0:2500"
  "6 2500 test_6m:0:2500"
)
# ----------------------------------------------------------------------------

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CONFIG:?Set CONFIG, e.g. CONFIG=sydra_paper_eyring_ism17_hrand}"
: "${VCTK_SRC:?Set VCTK_SRC to the VCTK wav48_silence_trimmed dir}"
CONDA_ENV="${CONDA_ENV:-gnn-ssl}"
N_JOBS="${N_JOBS:-1}"

NAME="${CONFIG#sydra_}"
SYDRA_DIR="$REPO/sydra"
DATA="$REPO/datasets/$NAME"
DATA_RAW="$DATA/raw"

fail() { echo "ERROR: $*" >&2; exit 1; }

[ "$NAME" != "$CONFIG" ] || fail "CONFIG must start with sydra_: $CONFIG"
# Config location: config/ or config/sydra/, not both
CONFIG_DIR=""
for d in "$REPO/config" "$REPO/config/sydra"; do
  if [ -f "$d/$CONFIG.yaml" ]; then
    [ -z "$CONFIG_DIR" ] || fail "$CONFIG.yaml exists in both config/ and config/sydra/"
    CONFIG_DIR="$d"
  fi
done
[ -n "$CONFIG_DIR" ] || fail "Missing config: $CONFIG.yaml in config/ or config/sydra/"
[ -d "$VCTK_SRC" ] || fail "Missing VCTK source dir: $VCTK_SRC"
[ ! -e "$DATA" ] || fail "Dataset already exists, refusing to overwrite: $DATA"
if grep -q "TRIM SIGNALS TO TARGET DURATION" "$SYDRA_DIR/sydra/generate_dataset.py"; then
  fail "Fork SYDRA still contains generation-time trimming"
fi
# An old SYDRA checkout would ignore the cut silently.
if grep -q "^output_duration_in_seconds:" "$CONFIG_DIR/$CONFIG.yaml" \
  && ! grep -q "output_duration_in_seconds" "$SYDRA_DIR/sydra/generate_dataset.py"; then
  fail "SYDRA checkout does not support output_duration_in_seconds (git submodule update --init --recursive)"
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HYDRA_FULL_ERROR=1

# Preflight: reference values, and the name's tags (SPEC.md naming scheme)
# must match the config.
python - "$CONFIG_DIR/$CONFIG.yaml" "$NAME" <<'PY'
import sys

import yaml

config_path, name = sys.argv[1:3]
config = yaml.safe_load(open(config_path))

reference = {
    "rt60": [0.3, 0.6],
    "signal_duration_in_seconds": 1,
    "random_seed": 0,
    "acoustic_simulator": "pyroomacoustics",
}
# Acoustic mode tags (docs/SPEC.md naming scheme). No mode tag = fixed-RT60 mode
# (the paper's). Each mode sets its flags and lists the axes that need a tag;
# keys of the other axes are ignored by SYDRA in that mode and not checked.
modes = {
    None: {"flags": {"anechoic": False, "use_reflectivity_biased_sampling": False},
           "axes": ("rt60_formula", "ism_order", "default_device_height")},
    "anechoic": {"flags": {"anechoic": True, "use_reflectivity_biased_sampling": False},
                 "axes": ("default_device_height",)},
    "reflectivity": {"flags": {"anechoic": False, "use_reflectivity_biased_sampling": True},
                     "axes": ("ism_order", "default_device_height")},
}
# Axis tags: tag -> (axis, {config key: value}). One tag per required axis.
# Dotted keys are nested (sources.source_coordinates).
tags = {
    "eyring": ("rt60_formula", {"rt60_formula": "eyring"}),
    "sabine": ("rt60_formula", {"rt60_formula": "sabine"}),
    "ism17": ("ism_order", {"ism_order": 17}),
    "ismauto": ("ism_order", {"ism_order": None}),
    # Height: all devices random z / all at z = 1 m / only the source at z = 1 m.
    "hrand": ("default_device_height",
              {"default_device_height": None, "sources.source_coordinates": None}),
    "h1": ("default_device_height",
           {"default_device_height": 1, "sources.source_coordinates": None}),
    "hz1": ("default_device_height",
            {"default_device_height": None, "sources.source_coordinates": [None, None, 1]}),
    # Saved recording: first 1 s only. No tag = full reverberant tail.
    "cut1s": ("output_duration_in_seconds", {"output_duration_in_seconds": 1}),
}
# Axes that apply in every mode and need no tag (no tag = key missing or null).
optional_axes = ("output_duration_in_seconds",)

prefix, *name_tags = name.split("_")
if prefix != "paper":
    raise SystemExit(f"Dataset name must start with paper_: {name}")
mode_tags = [t for t in name_tags if t in modes]
if len(mode_tags) > 1:
    raise SystemExit(f"Conflicting mode tags in {name}: {mode_tags}")
mode = mode_tags[0] if mode_tags else None
axis_tags = [t for t in name_tags if t not in modes]
unknown = [t for t in axis_tags if t not in tags]
if unknown:
    known = [m for m in modes if m] + list(tags)
    raise SystemExit(f"Unsupported tags in {name}: {unknown} (known: {known})")

expected = dict(reference)
expected.update(modes[mode]["flags"])
axes_seen = set()
for tag in axis_tags:
    axis, settings = tags[tag]
    if axis not in modes[mode]["axes"] + optional_axes:
        raise SystemExit(f"Tag {tag} ({axis}) does not apply in mode {mode or 'fixed-RT60'}: {name}")
    if axis in axes_seen:
        raise SystemExit(f"Conflicting tags for {axis} in {name}")
    axes_seen.add(axis)
    expected.update(settings)
for axis in modes[mode]["axes"]:
    if axis not in axes_seen:
        raise SystemExit(f"{name} needs a tag for {axis}")
for axis in optional_axes:
    if axis not in axes_seen and config.get(axis) is not None:
        raise SystemExit(f"{axis} is set in {config_path} but {name} has no tag for it")
if mode == "reflectivity" and expected["ism_order"] is None:
    raise SystemExit(f"{name}: reflectivity mode needs a numeric ISM order (no RT60 for the auto order)")

missing = object()
for key, want in expected.items():
    got = config
    for part in key.split("."):
        got = got.get(part, missing) if isinstance(got, dict) else missing
    if got is missing:
        raise SystemExit(f"{key} missing from {config_path}")
    if got != want:
        raise SystemExit(f"{key}: expected {want!r} for {name}, got {got!r}")
print(f"Config preflight OK: {name}")
PY

echo "=== $NAME -> $DATA ==="
mkdir -p "$DATA/logs" "$DATA_RAW"

for line in "${SPLITS[@]}"; do
  read -r n_mics n_samples splits <<< "$line"
  echo "=== generating ${n_mics}m: n_samples=$n_samples ==="
  (
    cd "$SYDRA_DIR"
    python main.py \
      --config-path "$CONFIG_DIR" \
      --config-name "$CONFIG" \
      "dataset_dir=$DATA_RAW/${n_mics}m" \
      "n_samples=$n_samples" \
      "mics.n_mics=$n_mics" \
      "n_jobs=$N_JOBS" \
      "sources.speech_signals_dir=$VCTK_SRC" \
      "hydra.run.dir=$DATA/logs/${n_mics}m"
  )
done

echo "=== splits ==="
for line in "${SPLITS[@]}"; do
  read -r n_mics n_samples splits <<< "$line"
  split_args=()
  for s in $splits; do split_args+=(--split "$s"); done
  # Moves samples into $DATA/<split>/ and removes $DATA_RAW/<n>m.
  python "$REPO/scripts/split_dataset.py" \
    --src "$DATA_RAW/${n_mics}m" --dst "$DATA" "${split_args[@]}"
done
rmdir "$DATA_RAW"

echo "=== check ==="
python - "$DATA" "${SPLITS[@]}" <<'PY'
import json
import sys
from pathlib import Path

import soundfile

root = Path(sys.argv[1])
for line in sys.argv[2:]:
    for split in line.split()[2:]:
        name, start, end = split.split(":")
        rows = json.loads((root / name / "metadata.json").read_text())
        n = len(rows)
        want = int(end) - int(start)
        assert n == want, f"{name}: expected {want}, got {n}"
        cut = "cut1s" in root.name.split("_")
        if cut:
            for row in rows:
                for wav in (root / name / row["signals_dir"]).glob("*.wav"):
                    frames = soundfile.info(str(wav)).frames
                    assert frames == row["sr"], f"{wav}: expected {row['sr']} samples (1 s), got {frames}"
        print(f"{name}: {n} samples" + (", all files 1 s" if cut else ""))
PY

echo "Dataset generation complete: $DATA"
