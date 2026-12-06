#!/usr/bin/env bash
# Run the whole pipeline for one experiment, in order:
#   1. generate (generate_dataset.sh)
#   2. baselines (eval_baselines.sh)
#   3. neural (train_eval_neural.sh)
#   4. analyze (analyze.py)
#
# Usage:
#   Edit DATASET and VCTK_SRC below, then: bash scripts/run_experiment.sh
#   Or override: DATASET=... STAGES="baselines analyze" bash scripts/run_experiment.sh
#
# Re-running is safe: a stage whose output is complete is skipped, so an
# interrupted run can be restarted with the same command. A stage with
# partial output stops the run (the stage scripts refuse to overwrite);
# finish or remove it by hand.
#
# Env:
#   DATASET    dataset name (config/[sydra/]sydra_<DATASET>.yaml); default set below
#   TAGS       pipeline tags, default "dftfull" -> experiment <DATASET>__<TAGS>
#   VCTK_SRC   VCTK wav48_silence_trimmed dir (generate stage); default set below
#   STAGES     default "generate baselines neural analyze"
#   N_JOBS     SYDRA workers for the generate stage (default 1; same data for any value)
#   SEEDS, MODELS, WANDB_MODE, CONDA_ENV   passed to the stage scripts
# Log: experiments/<experiment>/run_experiment.log (appended); the stages
# keep their own logs too.
set -Eeuo pipefail

# --- Edit before a run (environment variables of the same name override) ----
DATASET="${DATASET:-paper_eyring_ismauto_hrand}"
VCTK_SRC="${VCTK_SRC:-/home/akustika_5/projects/graph-ssl/data/signals/vctk/wav48_silence_trimmed}"
# ----------------------------------------------------------------------------

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S="$REPO/scripts"
TAGS="${TAGS:-dftfull}"
STAGES="${STAGES:-generate baselines neural analyze}"
SEEDS="${SEEDS:-0 1 2 3 4}"
MODELS="${MODELS:-gnn_gcc gnn_slf mpnn_gcc mpnn_slf}"
export SEEDS MODELS

EXPERIMENT="${DATASET}__${TAGS}"
DATA="$REPO/datasets/$DATASET"
EXP="$REPO/experiments/$EXPERIMENT"
SPLITS="train_5m train_7m val_5m val_7m test_4m test_5m test_6m test_7m"

fail() { echo "ERROR: $*" >&2; exit 1; }
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

[ -f "$REPO/config/sydra_$DATASET.yaml" ] || [ -f "$REPO/config/sydra/sydra_$DATASET.yaml" ] \
  || fail "Missing config: sydra_$DATASET.yaml in config/ or config/sydra/"
for st in $STAGES; do
  case "$st" in generate|baselines|neural|analyze) ;; *) fail "Unknown stage: $st" ;; esac
done

mkdir -p "$EXP"
exec > >(tee -a "$EXP/run_experiment.log") 2>&1
log "=== $EXPERIMENT: stages [$STAGES], seeds [$SEEDS], models [$MODELS]"
log "git $(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet || echo ' (dirty)')"
git -C "$REPO" submodule status --recursive | sed 's/^/    /'

data_complete() {
  local s
  for s in $SPLITS; do [ -f "$DATA/$s/metadata.json" ] || return 1; done
}

for st in $STAGES; do
  case "$st" in
  generate)
    if data_complete; then
      log "SKIP generate: $DATA complete"
    elif [ -e "$DATA" ]; then
      fail "Partial dataset: $DATA (remove it and re-run)"
    else
      [ -d "$VCTK_SRC" ] || fail "Missing VCTK_SRC dir: $VCTK_SRC"
      log "RUN generate"
      CONFIG="sydra_$DATASET" VCTK_SRC="$VCTK_SRC" bash "$S/generate_dataset.sh"
    fi
    ;;
  baselines)
    if [ -f "$EXP/baselines/per_sample/tdoa.csv" ] && [ -f "$EXP/baselines/per_sample/slf.csv" ]; then
      log "SKIP baselines: done"
    elif [ -e "$EXP/baselines" ]; then
      fail "Partial baselines: $EXP/baselines (remove it and re-run)"
    else
      log "RUN baselines"
      EXPERIMENT="$EXPERIMENT" bash "$S/eval_baselines.sh"
    fi
    ;;
  neural)
    done_n=0; started_n=0; total=0
    for m in $MODELS; do
      for s in $SEEDS; do
        total=$((total + 1))
        [ -f "$EXP/neural/per_sample/${m}_seed$s.csv" ] && done_n=$((done_n + 1))
        [ -e "$EXP/neural/train/$m/seed$s" ] && started_n=$((started_n + 1))
      done
    done
    if [ "$done_n" -eq "$total" ]; then
      log "SKIP neural: all $total runs done"
    elif [ "$started_n" -gt 0 ]; then
      fail "Neural: $done_n/$total runs done, $started_n started. Remove the unfinished train/<model>/seed<s> dirs and re-run with SEEDS/MODELS set to the missing runs."
    else
      log "RUN neural ($total runs)"
      EXPERIMENT="$EXPERIMENT" bash "$S/train_eval_neural.sh"
    fi
    ;;
  analyze)
    log "RUN analyze"
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-gnn-ssl}"
    (cd "$REPO" && python "$S/analyze.py" "$EXPERIMENT")
    ;;
  esac
done

log "=== $EXPERIMENT done"
