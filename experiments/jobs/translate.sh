#!/bin/bash
#SBATCH --job-name=translate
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
# Translate, then classify (experiments.eval.translate): the predictor carries a star of another survey over
# to the survey the readout knows (TO), the predicted curve is encoded, and the readout fitted on TO reads it.
# Nothing is trained. Submit from the repo root.
#   sbatch experiments/jobs/translate.sh RUN [RUN ...]
#   sbatch --export=ALL,MAX_ROWS=300 experiments/jobs/translate.sh RUN      (a quick smoke run)
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt). It needs the plain
# caches latents_v2_SURVEY.pt next to the checkpoint (experiments/jobs/matched.sh or survey_table.sh make them).
# Every step whose output exists is skipped, so a job that ran out of time is simply submitted again.
#
# For each source survey X of FROM, on the stars of SPLIT that every survey of ALL has:
#   direct_X      the readout fitted on TO reads the plain latents of X          (no translation)
#   trans_X       the same readout reads X carried over to TO                    (noise 0: the predictor's mean)
#   trans_X_nS    the same with noise of S template error bars on the predicted curve (NOISES)
#   trans3_X      the readout fitted on all the SEEN surveys reads X carried over to TO
# X = TO is the control: a curve of TO carried over to another sampling of TO (the cost of the step itself).
# The trans cards also rank the real TO vectors of the same stars against the translated ones (retrieval).
#   -> experiments/results/translate/RUN_SPLIT_*.json
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/work/hdd/bfrf/StarEmbed-shared/data/PC_matches}
TO=${TO:-ZTF}
FROM=${FROM:-ATLAS LINEAR ZTF}
SEEN=${SEEN:-ZTF ASASSN CSS}
ALL=${ALL:-ZTF ASASSN CSS ATLAS LINEAR}
NOISES=${NOISES:-1}
SPLIT=${SPLIT:-validation}
ROWS=""; TAG=""
if [ -n "${MAX_ROWS:-}" ]; then ROWS="--max-rows $MAX_ROWS"; TAG="_rows$MAX_ROWS"; EPOCHS=${EPOCHS:-2}; else EPOCHS=${EPOCHS:-40}; fi
OUT=experiments/results/translate
mkdir -p $OUT experiments/logs
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/translate.sh RUN [RUN ...]"; exit 2; fi
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    dir=$(dirname "$ck")
    name=$(basename "$dir")
    pre="$OUT/${name}${TAG}_${SPLIT}"
    plain() { echo "$dir/latents_v2_${1}${TAG}.pt"; }
    echo "=================== $name ($(date +%H:%M))"
    ids=""; fit3=""
    for s in $ALL; do ids="$ids $(plain $s)"; done
    for s in $SEEN; do fit3="$fit3 $(plain $s)"; done
    card() {  # card NAME FIT... -- SCORE [extra flags]
        local nm=$1; shift
        local fit=""
        while [ "$1" != "--" ]; do fit="$fit $1"; shift; done
        shift
        [ -f "${pre}_$nm.json" ] || python -m experiments.eval.card_xsurvey --fit $fit --score "$@" --score-split "$SPLIT" \
            --test-ids-from $ids --out "$OUT" --name "$(basename $pre)_$nm" --epochs "$EPOCHS" ${CARD_ARGS:-} || st=$?
    }
    for x in $FROM; do
        echo "------------------- $x -> $TO ($(date +%H:%M))"
        card "direct_$x" "$(plain $TO)" -- "$(plain $x)"
        for nz in 0 $NOISES; do
            if [ "$nz" = 0 ]; then sfx=""; else sfx="_n$nz"; fi
            tc="$dir/latents_v2_${x}-as-${TO}${sfx}${TAG}.pt"
            [ -f "$tc" ] || python -m experiments.eval.translate --ckpt "$ck" --data-from "$DATA/${x}xPC" --data-to "$DATA/${TO}xPC" \
                --splits "$SPLIT" --noise "$nz" --workers 12 $ROWS --out "$tc" ${TRANS_ARGS:-} || st=$?
            card "trans_$x$sfx" "$(plain $TO)" -- "$tc" --pair-cache "$(plain $TO)"
            [ "$nz" = 0 ] && card "trans3_$x" $fit3 -- "$tc"
        done
    done
done
echo "exit $st"
exit $st
