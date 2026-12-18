# Shared helpers for eval_baselines.sh and train_eval_neural.sh. Source it:
#   source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
#
# Sets REPO, DATASET, DATA_ROOT (exported, read by config/evaluate.yaml and
# config/train.yaml) and EXP from EXPERIMENT=<dataset>__<pipeline tags>,
# activates the conda env (CONDA_ENV, default gnn-ssl) and cds to REPO.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

fail() { echo "ERROR: $*" >&2; exit 1; }
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

: "${EXPERIMENT:?Set EXPERIMENT, e.g. EXPERIMENT=paper_eyring_ismauto_hrand__dftfull}"
DATASET="${EXPERIMENT%%__*}"
[ "$DATASET" != "$EXPERIMENT" ] || fail "EXPERIMENT must be <dataset>__<pipeline tags>: $EXPERIMENT"
export DATA_ROOT="$REPO/datasets/$DATASET"
EXP="$REPO/experiments/$EXPERIMENT"

# Pipeline tags -> feature settings (docs/SPEC.md naming; DECISIONS "DFT"). The DFT
# tag selects the GCC-PHAT DFT of the GCC features and TDOA (config/features.yaml
# gcc_*). Passed explicitly to every train/eval call, so .hydra/overrides.yaml records it.
PIPELINE_TAGS="${EXPERIMENT#*__}"
case "$PIPELINE_TAGS" in
  dftfull|fullframe) FEATURE_SETTINGS=(gcc_dft=full) ;;   # fullframe: legacy name
  dft1024framed) FEATURE_SETTINGS=(gcc_dft=framed gcc_n_dft=1024 gcc_hop_size=512) ;;
  *) fail "Unsupported pipeline tags '$PIPELINE_TAGS' (implemented: dftfull, dft1024framed)" ;;
esac

# feature_overrides: one Hydra override per setting, on the root features block
# (every model's model.features interpolates it: config/model/*.yaml).
feature_overrides() {
  local s
  for s in "${FEATURE_SETTINGS[@]}"; do printf 'features.%s\n' "$s"; done
}

# require_splits <split> ...: each must be a generated dataset split.
require_splits() {
  local s
  for s in "$@"; do
    [ -f "$DATA_ROOT/$s/metadata.json" ] || fail "Missing dataset split: $DATA_ROOT/$s"
  done
}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-gnn-ssl}"
export HYDRA_FULL_ERROR=1 MPLBACKEND=Agg PYTHONPATH="$REPO"
cd "$REPO"

# run_eval <run_dir> <csv> <run_label> <KEY> <model config> [checkpoint] [seed]
# Evaluates one model on test_4m..test_7m (config/evaluate.yaml). Hydra runs in
# <run_dir> (evaluate.py writes results.csv and outputs/*.pdf to the cwd); the
# per-sample CSV gets sample_idx, seed, run_label, checkpoint columns.
run_eval() {
  local run_dir="$1" csv="$2" label="$3" key="$4" model="$5"
  local ckpt="${6:-}" seed="${7:-}"
  local args=(--config-name evaluate "+model@evaluation.models.$key=$model")
  mapfile -t -O "${#args[@]}" args < <(feature_overrides)
  [ -z "$ckpt" ] || args+=("+inputs_eval.checkpoint_paths.$key=$ckpt")

  mkdir -p "$run_dir/outputs" "$(dirname "$csv")"
  rm -f "$run_dir/results.csv"
  log "EVAL $label -> $run_dir"
  python evaluate.py "${args[@]}" \
    "hydra.run.dir=$run_dir" "hydra.job.chdir=True" \
    2>&1 | tee "$run_dir/evaluate_console.log"
  [ -f "$run_dir/results.csv" ] || fail "Evaluation did not produce $run_dir/results.csv"

  python - "$run_dir/results.csv" "$csv" "$label" "$ckpt" "$seed" <<'PY'
import sys

import pandas as pd

src, dst, label, ckpt, seed = sys.argv[1:6]
df = pd.read_csv(src)
df["sample_idx"] = df.groupby("dataset", sort=False).cumcount()
df["seed"] = int(seed) if seed else pd.NA
df["run_label"] = label
df["checkpoint"] = ckpt if ckpt else pd.NA
df.to_csv(dst, index=False)
PY
  log "Wrote $csv"
}
