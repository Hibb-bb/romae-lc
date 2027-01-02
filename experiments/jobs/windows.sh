#!/bin/bash
#SBATCH --job-name=windows
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=02:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The read-outs at several window lengths (the evaluation rule of docs/PLAN.md: 100, 250 and 1,000 days).
# Submit from the repo root.
#   sbatch experiments/jobs/windows.sh RUN [RUN ...]
#   sbatch --export=ALL,MAX_ROWS=300 experiments/jobs/windows.sh RUN      (a quick smoke run)
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
# Every step whose output exists is skipped, so a job that ran out of time is simply submitted again.
#
# For each run, window length W and survey X:
# 1. the latent cache next to the checkpoint: latents_v2_X_wW.pt (train + validation; with SPLIT=test also
#    latents_v2_X_test_wW.pt). At the checkpoint's own length (250 days) the cache of survey_table.sh and
#    matched.sh, latents_v2_X.pt, is used, so nothing is encoded twice.
# 2. one read-out, fitted on X's own train stars and scored on X's stars of SPLIT (card_xsurvey)
#    -> experiments/results/windows/RUN_SPLIT_wW_own_X.json
# A star with no window of at least the minimum number of points at a length is not scored at that length:
# read the number of scored stars in the result next to the score.
#
# Settings (environment):
#   DATA      the folder with ZTFxPC, ASASSNxPC, ... (default: the shared new-split folder on Delta AI)
#   SURVEYS   default "ZTF ASASSN CSS ATLAS LINEAR"
#   WINDOWS   window lengths in days (default "100 250 1000")
#   BASE      the checkpoint's own window length, whose caches have no _wW tag (default 250)
#   SPLIT     validation (default) or test
#   MAX_ROWS  rows per split for a quick smoke run; caches and results get the tag "_rowsN"
#   EPOCHS    probe epochs (default 40; 2 with MAX_ROWS)
#   WORKERS   data workers of the encoding (default 12)
#   ENC_ARGS, CARD_ARGS   extra flags for experiments.eval.encode and experiments.eval.card_xsurvey
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/work/hdd/bfrf/StarEmbed-shared/data/PC_matches}
SURVEYS=${SURVEYS:-ZTF ASASSN CSS ATLAS LINEAR}
WINDOWS=${WINDOWS:-100 250 1000}
BASE=${BASE:-250}
SPLIT=${SPLIT:-validation}
WORKERS=${WORKERS:-12}
case "$SPLIT" in validation|test) ;; *) echo "SPLIT must be validation or test"; exit 2 ;; esac
ROWS=""; TAG=""
if [ -n "${MAX_ROWS:-}" ]; then ROWS="--max-rows $MAX_ROWS"; TAG="_rows$MAX_ROWS"; fi
if [ -n "${MAX_ROWS:-}" ]; then EPOCHS=${EPOCHS:-2}; else EPOCHS=${EPOCHS:-40}; fi
OUT=experiments/results/windows
mkdir -p $OUT experiments/logs
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/windows.sh RUN [RUN ...]"; exit 2; fi
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    dir=$(dirname "$ck")
    name=$(basename "$dir")
    for w in $WINDOWS; do
        if [ "$w" = "$BASE" ]; then wt=""; else wt="_w$w"; fi
        echo "=================== $name, $w days ($(date +%H:%M))"
        for x in $SURVEYS; do
            fit="$dir/latents_v2_${x}${wt}${TAG}.pt"
            if [ "$SPLIT" = test ]; then score="$dir/latents_v2_${x}_test${wt}${TAG}.pt"; else score="$fit"; fi
            res="${name}${TAG}_${SPLIT}_w${w}_own_$x"
            [ -f "$OUT/$res.json" ] && continue
            [ -f "$fit" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA/${x}xPC" --surveys all --window "$w" --workers "$WORKERS" $ROWS --out "$fit" ${ENC_ARGS:-} || st=$?
            if [ "$SPLIT" = test ]; then
                [ -f "$score" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA/${x}xPC" --surveys all --window "$w" --workers "$WORKERS" --splits test $ROWS --out "$score" ${ENC_ARGS:-} || st=$?
            fi
            [ -f "$fit" ] && [ -f "$score" ] || continue
            python -m experiments.eval.card_xsurvey --fit "$fit" --score "$score" --score-split "$SPLIT" \
                --out "$OUT" --name "$res" --epochs "$EPOCHS" ${CARD_ARGS:-} || st=$?
        done
    done
done
echo "exit $st ($(date +%H:%M))"
exit $st
