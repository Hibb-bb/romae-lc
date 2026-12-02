#!/bin/bash
#SBATCH --job-name=xsurvey
#SBATCH --account=p32593
#SBATCH --partition=gengpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=12:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The cross-survey evaluation of one or more runs, on the ZTF-ATLAS-ASASSN-min2 data. Submit from the repo root.
#   sbatch experiments/jobs/xsurvey.sh RUN [RUN ...]
#   sbatch --export=ALL,HAND=1 experiments/jobs/xsurvey.sh             (baseline 0 only, no run needed)
#   sbatch --export=ALL,MAX_ROWS=300 experiments/jobs/xsurvey.sh RUN   (a quick smoke run)
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
#
# For each run:
# 1. Latent caches per survey, next to the checkpoint (a cache that exists is not made again):
#      latents_min2_ZTF.pt, latents_min2_ASASSN.pt, latents_min2_ATLAS.pt             train + validation
#      latents_min2_ZTF_test.pt, latents_min2_ASASSN_test.pt, latents_min2_ATLAS_test.pt   test
#    Each encode prints how many stars have at least one valid window. Read that line for ATLAS.
# 2. The card (experiments.eval.card_xsurvey) -> experiments/results/xsurvey/RUN_FIT_to_SCORE.json:
#      fit ZTF          -> score ZTF, ASASSN, ATLAS
#      fit ASASSN       -> score ASASSN
#      fit ATLAS        -> score ATLAS
#      fit ZTF + ASASSN -> score ATLAS
#    Retrieval and the survey probe use the pairs ZTF with ATLAS, ZTF with ASASSN, ASASSN with ATLAS.
#
# Settings (environment):
#   HAND=1      also baseline 0: hand-made features and a random forest (experiments.eval.rf_xsurvey)
#               -> experiments/results/xsurvey_hand/FIT_to_SCORE/. With no RUN, only this is run.
#   MAX_ROWS    rows per split for a quick smoke run (passed as --max-rows everywhere). The caches and the
#               results then get the tag "_rowsN" in their names, so they never mix with the full ones.
#   DATA        the data root (default $PC_MATCHES/ZTF-ATLAS-ASASSN-min2)
#   EPOCHS      probe epochs (default 40; 2 with MAX_ROWS)
#   CARD_ARGS   extra flags for experiments.eval.card_xsurvey
#   RF_ARGS     extra flags for experiments.eval.rf_xsurvey (e.g. "--skip-hpo")
#   VENV        the python environment (default .venv; without a .venv folder, /projects/bfrf/hibb/romae-lc/.venv)
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
# A machine without /projects/bfrf (Quest) keeps the PC_matches sets elsewhere; experiments/data.py
# reads PC_MATCHES. Set it yourself to override.
[ -d /projects/bfrf/data/PC_matches ] || export PC_MATCHES=${PC_MATCHES:-/projects/b1094/StarEmbed/data/PC_matches}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-${PC_MATCHES:-/projects/bfrf/data/PC_matches}/ZTF-ATLAS-ASASSN-min2}
SURVEYS="ZTF ASASSN ATLAS"
ROWS=""; TAG=""
if [ -n "${MAX_ROWS:-}" ]; then ROWS="--max-rows $MAX_ROWS"; TAG="_rows$MAX_ROWS"; fi
EPOCHS=${EPOCHS:-$([ -n "${MAX_ROWS:-}" ] && echo 2 || echo 40)}
if [ $# -eq 0 ] && [ "${HAND:-0}" != 1 ]; then
    echo "usage: sbatch experiments/jobs/xsurvey.sh RUN [RUN ...]   (or HAND=1 for baseline 0)"; exit 2
fi
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    dir=$(dirname "$ck")
    name=$(basename "$dir")
    # 1. the caches
    for s in $SURVEYS; do
        fit=$dir/latents_min2_${s}${TAG}.pt
        test=$dir/latents_min2_${s}${TAG}_test.pt
        [ -f "$fit" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA" --surveys "$s" $ROWS --out "$fit" || st=$?
        [ -f "$test" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA" --surveys "$s" $ROWS --splits test --out "$test" || st=$?
    done
    # 2. the cards. card FIT SCORE PAIR: FIT is one survey or "A+B"; PAIR is the other survey of retrieval and the survey probe.
    card() {
        local fits="" f
        for f in ${1//+/ }; do fits="$fits $dir/latents_min2_${f}${TAG}.pt"; done
        python -m experiments.eval.card_xsurvey --fit $fits --score "$dir/latents_min2_${2}${TAG}_test.pt" \
            --pair-cache "$dir/latents_min2_${3}${TAG}_test.pt" --score-fit "$dir/latents_min2_${2}${TAG}.pt" --pair-fit "$dir/latents_min2_${3}${TAG}.pt" \
            --name "${name}${TAG}_${1}_to_${2}" --epochs "$EPOCHS" ${CARD_ARGS:-} || st=$?
    }
    card ZTF ZTF ASASSN
    card ZTF ASASSN ZTF
    card ZTF ATLAS ZTF
    card ASASSN ASASSN ATLAS
    card ATLAS ATLAS ASASSN
    card ZTF+ASASSN ATLAS ZTF
done
if [ "${HAND:-0}" = 1 ]; then
    hand() {
        python -m experiments.eval.rf_xsurvey --data "$DATA" --fit-surveys ${1//+/ } --score-survey "$2" $ROWS \
            --out "experiments/results/xsurvey_hand/${1}_to_${2}${TAG}" --n-jobs 16 ${RF_ARGS:-} || st=$?
    }
    hand ZTF ZTF
    hand ASASSN ASASSN
    hand ATLAS ATLAS
    hand ZTF+ASASSN ATLAS
fi
echo "exit $st"
exit $st
