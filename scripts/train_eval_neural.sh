#!/usr/bin/env bash
# Train and evaluate the neural models of an experiment, one run per model x seed.
#
# Usage:
#   EXPERIMENT=paper_eyring_ismauto_hrand__dftfull bash scripts/train_eval_neural.sh
#   EXPERIMENT=... SEEDS="0" MODELS="gnn_gcc" bash scripts/train_eval_neural.sh
#
# Dataset: datasets/<EXPERIMENT before "__">/ (train/val 5m+7m, test 4m..7m).
# Recipe:  config/train.yaml (paper, docs/SPEC.md "Training"); checked below.
# Output:  experiments/<EXPERIMENT>/neural/
#            train/<model>/seed<s>/   Hydra run dir, logs/, best.ckpt (relative link)
#            eval/<model>/seed<s>/    Hydra run dir, results.csv, console log
#            per_sample/<model>_seed<s>.csv
#            run.log                  this script's output (appended)
# Refuses to start if any requested train/<model>/seed<s> already exists, so
# new seeds or models can be added to an existing experiment.
#
# Env:
#   EXPERIMENT  required
#   SEEDS       default "0 1 2 3 4"
#   MODELS      config/model names, default the four headline models
#   WANDB_MODE  default offline
#   CONDA_ENV   default gnn-ssl
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SEEDS="${SEEDS:-0 1 2 3 4}"
MODELS="${MODELS:-gnn_gcc gnn_slf mpnn_gcc mpnn_slf}"
export WANDB_MODE="${WANDB_MODE:-offline}" PYTHONUNBUFFERED=1
OUT="$EXP/neural"

# --- Preflight --------------------------------------------------------------
require_splits train_5m train_7m val_5m val_7m test_4m test_5m test_6m test_7m
for model in $MODELS; do
  [ -f "config/model/$model.yaml" ] || fail "Missing config/model/$model.yaml"
  for seed in $SEEDS; do
    [ ! -e "$OUT/train/$model/seed$seed" ] \
      || fail "Run already exists, refusing to overwrite: $OUT/train/$model/seed$seed"
  done
done

mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
trap 'log "FAILED at line $LINENO: $BASH_COMMAND"' ERR
log "EXPERIMENT=$EXPERIMENT MODELS=($MODELS) SEEDS=($SEEDS) WANDB_MODE=$WANDB_MODE"

# Recipe guard: fails if config/train.yaml drifts from docs/SPEC.md (patience is a
# per-experiment default, not checked: docs/PIPELINE_DESIGN.md §4).
python - <<'PY' || fail "config/train.yaml does not match the paper recipe"
from hydra import compose, initialize_config_dir
import os

with initialize_config_dir(config_dir=os.path.abspath("config"), version_base="1.1"):
    cfg = compose(config_name="train", overrides=["+model@_here_=gnn_gcc"])

expected = {
    "training.batch_size": 32,
    "training.learning_rate": 0.0005,
    "training.n_epochs": 100,
    "training.optimizer": "adam",
    "training.use_learning_rate_scheduler": False,
    "training.early_stopping.enabled": True,
    "training.early_stopping.key_to_monitor": "validation_loss",
    "targets.type": "grid",
    "targets.loss": "l1",
    "targets.n_points_per_axis": 25,
    "targets.squared": False,
    "dataset.n_input_seconds": 0.5,
}
for key, want in expected.items():
    node = cfg
    for part in key.split("."):
        node = node[part]
    if node != want:
        raise SystemExit(f"{key}: expected {want!r}, got {node!r}")
print("Paper recipe OK")
PY

# --- W&B grouping ---------------------------------------------------------
# group <experiment>/<model> (its seeds form one group), job_type train,
# tags = data tags + pipeline tags, run config = experiment/dataset/axes/model/seed.
# Data axes come from the name (paper_<formula>_<order>_<height>[_cut1s]); "unknown" otherwise.
PIPELINE_TAGS="${EXPERIMENT#*__}"
IFS=_ read -r -a DATA_TAGS <<< "${DATASET#paper_}"
if [ "${#DATA_TAGS[@]}" -ge 3 ]; then
  AX_FORMULA="${DATA_TAGS[0]}" AX_ORDER="${DATA_TAGS[1]}" AX_HEIGHT="${DATA_TAGS[2]}"
else
  AX_FORMULA=unknown AX_ORDER=unknown AX_HEIGHT=unknown
fi
WANDB_TAGS="$(IFS=,; echo "${DATA_TAGS[*]},${PIPELINE_TAGS//_/,}")"

# --- Runs -------------------------------------------------------------------
# train_run <model> <seed>: trains into train/<model>/seed<s>, links best.ckpt.
train_run() {
  local model="$1" seed="$2"
  local run_dir="$OUT/train/$model/seed$seed"
  mkdir -p "$run_dir"
  log "TRAIN $model seed $seed -> $run_dir"
  local features
  mapfile -t features < <(feature_overrides model)
  python train.py --config-name train \
    "+model@_here_=$model" \
    "${features[@]}" \
    "training.seed=$seed" \
    "+training.wandb.enabled=true" \
    "+training.wandb.project=GNN-SSL" \
    "+training.wandb.run_name=${EXPERIMENT}_${model}_seed${seed}" \
    "+training.wandb.log_model=false" \
    "+training.wandb.group=$EXPERIMENT/$model" \
    "+training.wandb.job_type=train" \
    "+training.wandb.tags=[$WANDB_TAGS]" \
    "+training.wandb.run_config={experiment:$EXPERIMENT,dataset:$DATASET,rt60_formula:$AX_FORMULA,ism_order:$AX_ORDER,height:$AX_HEIGHT,model:$model,seed:$seed}" \
    "hydra.run.dir=$run_dir" "hydra.job.chdir=True" \
    2>&1 | tee "$run_dir/train_console.log"

  # ModelCheckpoint keeps one weights-*.ckpt (best validation_loss) besides last.ckpt.
  local best
  best="$(cd "$run_dir" && find logs/lightning_logs -type f -name 'weights-*.ckpt' \
    -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
  [ -n "$best" ] || fail "No weights-*.ckpt under $run_dir/logs/lightning_logs"
  ln -sfn "$best" "$run_dir/best.ckpt"
  log "best.ckpt -> $best"
}

for model in $MODELS; do
  key="$(printf '%s' "$model" | tr '[:lower:]' '[:upper:]')"
  for seed in $SEEDS; do
    train_run "$model" "$seed"
    run_eval "$OUT/eval/$model/seed$seed" "$OUT/per_sample/${model}_seed$seed.csv" \
      "$model/seed$seed" "$key" "$model" "$OUT/train/$model/seed$seed/best.ckpt" "$seed"
  done
done

log "Done. Per-sample results: $OUT/per_sample"
