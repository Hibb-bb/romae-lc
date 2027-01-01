#!/bin/bash
#SBATCH --job-name=matched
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
# The same stars in every survey: is the star hard, or the survey? (experiments.eval.matched)
# Submit from the repo root.
#   sbatch experiments/jobs/matched.sh RUN [RUN ...]
#   sbatch --export=ALL,MAX_ROWS=300 experiments/jobs/matched.sh RUN      (a quick smoke run)
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
# Every step whose output exists is skipped, so a job that ran out of time is simply submitted again.
#
# For each run:
# 1. One latent cache per survey next to the checkpoint, latents_v2_SURVEY.pt (train + validation): the cache
#    of survey_table.sh, used again if it exists.
# 2. Two readouts per survey X, both scored on the stars of SPLIT that EVERY survey has (so all the numbers
#    are on the same stars), with the answer for every star saved (card_xsurvey --save-pred):
#      own_X     fitted on X's own train stars
#      strict_X  fitted on the seen surveys without X (for an unseen survey: on all the seen surveys)
#    -> experiments/results/matched/RUN_SPLIT_{own,strict}_X.{json,npz}
# 3. For each pair A:B of PAIRS: matched errors (do the same stars fail; the data cost and the shift cost) and
#    matched period (does the period layer find the same frequency in A and in B)
#    -> experiments/results/matched/RUN_SPLIT_A_B_{errors,period}.json
#
# Settings (environment):
#   DATA      the folder with ZTFxPC, ASASSNxPC, ... (default: the shared new-split folder on Delta AI)
#   SEEN      the surveys the encoder was trained on (default "ZTF ASASSN CSS")
#   UNSEEN    the surveys it never saw (default "ATLAS LINEAR")
#   PAIRS     the pairs compared (default "ZTF:ATLAS ZTF:LINEAR ZTF:ASASSN ZTF:CSS ASASSN:ATLAS")
#   SPLIT     validation (default) or test (test also makes the caches latents_v2_SURVEY_test.pt)
#   MAX_ROWS  rows per split for a quick smoke run; caches and results get the tag "_rowsN"
#   EPOCHS    probe epochs (default 40; 2 with MAX_ROWS)
#   STEPS     which steps run (default "cache cards errors period")
#   ENC_ARGS, CARD_ARGS   extra flags for experiments.eval.encode and experiments.eval.card_xsurvey
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/work/hdd/bfrf/StarEmbed-shared/data/PC_matches}
SEEN=${SEEN:-ZTF ASASSN CSS}
UNSEEN=${UNSEEN:-ATLAS LINEAR}
PAIRS=${PAIRS:-ZTF:ATLAS ZTF:LINEAR ZTF:ASASSN ZTF:CSS ASASSN:ATLAS}
SPLIT=${SPLIT:-validation}
STEPS=${STEPS:-cache cards errors period}
case "$SPLIT" in validation|test) ;; *) echo "SPLIT must be validation or test"; exit 2 ;; esac
ROWS=""; TAG=""
if [ -n "${MAX_ROWS:-}" ]; then ROWS="--max-rows $MAX_ROWS"; TAG="_rows$MAX_ROWS"; fi
if [ -n "${MAX_ROWS:-}" ]; then EPOCHS=${EPOCHS:-2}; else EPOCHS=${EPOCHS:-40}; fi
OUT=experiments/results/matched
mkdir -p $OUT experiments/logs
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/matched.sh RUN [RUN ...]"; exit 2; fi
has() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    dir=$(dirname "$ck")
    name=$(basename "$dir")
    cache() { echo "$dir/latents_v2_${1}${TAG}.pt"; }
    tcache() { echo "$dir/latents_v2_${1}_test${TAG}.pt"; }
    scored() { if [ "$SPLIT" = test ]; then tcache "$1"; else cache "$1"; fi; }
    base="${name}${TAG}_${SPLIT}"
    pre="$OUT/$base"
    echo "=================== $name ($(date +%H:%M))"
    # 1. the caches
    if has cache; then
        for s in $SEEN $UNSEEN; do
            [ -f "$(cache $s)" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA/${s}xPC" --surveys all --workers 12 $ROWS --out "$(cache $s)" ${ENC_ARGS:-} || st=$?
            if [ "$SPLIT" = test ]; then
                [ -f "$(tcache $s)" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA/${s}xPC" --surveys all --workers 12 --splits test $ROWS --out "$(tcache $s)" ${ENC_ARGS:-} || st=$?
            fi
        done
    fi
    # 2. the readouts, all scored on the stars every survey has
    if has cards; then
        for x in $SEEN $UNSEEN; do
            others=""; fit=""
            for s in $SEEN $UNSEEN; do [ "$s" = "$x" ] || others="$others $(scored $s)"; done
            for s in $SEEN; do [ "$s" = "$x" ] || fit="$fit $(cache $s)"; done
            [ -f "${pre}_own_$x.npz" ] || python -m experiments.eval.card_xsurvey --fit "$(cache $x)" --score "$(scored $x)" --score-split "$SPLIT" \
                --test-ids-from $others --out "$OUT" --name "${base}_own_$x" --save-pred "${pre}_own_$x.npz" --epochs "$EPOCHS" ${CARD_ARGS:-} || st=$?
            [ -f "${pre}_strict_$x.npz" ] || python -m experiments.eval.card_xsurvey --fit $fit --score "$(scored $x)" --score-split "$SPLIT" \
                --test-ids-from $others --out "$OUT" --name "${base}_strict_$x" --save-pred "${pre}_strict_$x.npz" --epochs "$EPOCHS" ${CARD_ARGS:-} || st=$?
        done
    fi
    # 3. the pairs
    for pair in $PAIRS; do
        a=${pair%%:*}; b=${pair##*:}
        if has errors; then
            python -m experiments.eval.matched errors --a "${pre}_own_$a.npz" --b "${pre}_own_$b.npz" --a-strict "${pre}_strict_$a.npz" --b-strict "${pre}_strict_$b.npz" \
                --cache-a "$(scored $a)" --cache-b "$(scored $b)" --split "$SPLIT" --names "$a" "$b" --out "${pre}_${a}_${b}_errors.json" || st=$?
        fi
        if has period; then
            [ -f "${pre}_${a}_${b}_period.json" ] || python -m experiments.eval.matched period --ckpt "$ck" --data-a "$DATA/${a}xPC" --data-b "$DATA/${b}xPC" --split "$SPLIT" \
                $ROWS --names "$a" "$b" --save "${pre}_${a}_${b}_period.npz" --out "${pre}_${a}_${b}_period.json" || st=$?
        fi
    done
done
echo "exit $st ($(date +%H:%M))"
exit $st
