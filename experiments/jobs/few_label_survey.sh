#!/bin/bash
#SBATCH --job-name=few_label_survey
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=06:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# Few labels on a survey the encoder never saw: how many labelled stars of the new survey does a readout on
# the frozen features need? The protocol of the ELAsTiCC test (experiments.eval.few_label): n labelled stars
# per class drawn from the survey's train stars, logistic regression and the nearest class mean with nothing
# to tune, macro F1 on the survey's TEST stars, 30 draws. The draws depend on the labels and the seed alone,
# so every model gets the same labelled stars. Submit from the repo root.
#   sbatch experiments/jobs/few_label_survey.sh RUN [RUN ...]
#   sbatch --export=ALL,MAX_ROWS=300 experiments/jobs/few_label_survey.sh RUN      (a quick smoke run)
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
# It reads the caches of survey_table.sh with SPLIT=test (latents_v2_SURVEY.pt and latents_v2_SURVEY_test.pt,
# next to the checkpoint) and makes them if they are missing (that part needs the GPU).
# -> experiments/results/few_label_survey/RUN_SURVEY/results.json and tables.md
# The point "0 labels of the new survey" is not made here: it is the card seen_to_SURVEY of survey_table.sh
# (the readout of the seen surveys, applied as it is).
#
# Settings (environment):
#   DATA      the folder with ATLASxPC, ... (default: the shared new-split folder on Delta AI)
#   SURVEYS   the surveys tested (default "ATLAS LINEAR")
#   NS        labels per class, 0 = all labels (default "1 5 20 0", as in the ELAsTiCC table)
#   MAX_ROWS  rows per split for a quick smoke run; caches and results get the tag "_rowsN"
#   ENC_ARGS  extra flags for experiments.eval.encode;  FEW_ARGS  extra flags for few_label (e.g. "--draws 10")
#   VENV      the python environment (default .venv; without a .venv folder, /projects/bfrf/hibb/romae-lc/.venv)
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/work/hdd/bfrf/StarEmbed-shared/data/PC_matches}
SURVEYS=${SURVEYS:-ATLAS LINEAR}
NS=${NS:-1 5 20 0}
ROWS=""; TAG=""
if [ -n "${MAX_ROWS:-}" ]; then ROWS="--max-rows $MAX_ROWS"; TAG="_rows$MAX_ROWS"; fi
OUT=experiments/results/few_label_survey
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/few_label_survey.sh RUN [RUN ...]"; exit 2; fi
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    dir=$(dirname "$ck")
    name=$(basename "$dir")
    for s in $SURVEYS; do
        fit="$dir/latents_v2_${s}${TAG}.pt"; test="$dir/latents_v2_${s}_test${TAG}.pt"
        [ -f "$fit" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA/${s}xPC" --surveys all $ROWS --out "$fit" ${ENC_ARGS:-} || st=$?
        [ -f "$test" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA/${s}xPC" --surveys all --splits test $ROWS --out "$test" ${ENC_ARGS:-} || st=$?
        o="$OUT/${name}_${s}${TAG}"
        if [ -f "$o/results.json" ] && [ "${FORCE:-0}" != 1 ]; then echo "$o exists: skipped"; continue; fi
        echo "===== $name on $s"
        CUDA_VISIBLE_DEVICES= python -m experiments.eval.few_label --latents "$fit" --test-latents "$test" --features mean \
            --data "$DATA/${s}xPC" $ROWS --ns $NS --out "$o" ${FEW_ARGS:-} || st=$?
    done
done
echo "exit $st"
exit $st
