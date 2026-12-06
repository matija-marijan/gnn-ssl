#!/usr/bin/env bash
# Evaluate the classical baselines (TDOA, SLF) of an experiment. No training.
#
# Usage:
#   EXPERIMENT=paper_eyring_ismauto_hrand__dftfull bash scripts/eval_baselines.sh
#
# Dataset: datasets/<EXPERIMENT before "__">/test_{4,5,6,7}m.
# Output:  experiments/<EXPERIMENT>/baselines/
#            eval/{tdoa,slf}/        Hydra run dir, results.csv, console log
#            per_sample/{tdoa,slf}.csv
# Refuses to overwrite existing baselines.
#
# Env: EXPERIMENT (required), CONDA_ENV (default gnn-ssl).
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

OUT="$EXP/baselines"
require_splits test_4m test_5m test_6m test_7m
[ ! -e "$OUT" ] || fail "Baselines already exist, refusing to overwrite: $OUT"

# label KEY model-config
run_eval "$OUT/eval/tdoa" "$OUT/per_sample/tdoa.csv" tdoa TDOA tdoa_least_squares
run_eval "$OUT/eval/slf"  "$OUT/per_sample/slf.csv"  slf  SLF  srp_phat

log "Baselines done: $OUT/per_sample"
