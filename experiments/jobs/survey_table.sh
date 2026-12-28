#!/bin/bash
#SBATCH --job-name=survey_table
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=10:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The per-survey table of the paper: class F1 and the period scores of one or more runs on each survey by
# itself, the surveys the encoder was trained on (SEEN) and the surveys it never saw (UNSEEN). The encoder is
# given the light curve of ONE survey; the frozen features are read by the usual probes (card_xsurvey).
# Submit from the repo root.
#   sbatch experiments/jobs/survey_table.sh RUN [RUN ...]                         (validation stars)
#   sbatch --export=ALL,SPLIT=test experiments/jobs/survey_table.sh RUN [RUN ...] (test stars: once, at the end)
#   sbatch --export=ALL,MAX_ROWS=300 experiments/jobs/survey_table.sh RUN         (a quick smoke run)
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
#
# For each run:
# 1. One latent cache per survey, next to the checkpoint: latents_v2_SURVEY.pt (train + validation; the cache
#    of xsurvey_unseen.sh and single_band.sh, used again if it exists) and, with SPLIT=test,
#    latents_v2_SURVEY_test.pt. From the data folder DATA/SURVEYxPC.
#    Also one cache of the joined seen set and one of the joined unseen set (A+B+C: one row per star with
#    the points of all its surveys on one time axis, as in training).
# 2. The cards -> experiments/results/survey_table/RUN_SPLIT_FIT_to_X.json, with FIT one of:
#      seen_to_X    the table's number: the readout is fitted on the seen surveys together (one row per star
#                   and survey) and scored on survey X by itself. For an unseen survey this is the strict
#                   number: nothing of the unseen survey is used, no labels and no light curves.
#      own_to_X     the readout is fitted on the train stars of X and scored on X. For a seen survey this is
#                   what a user with that one survey gets. For an unseen survey it needs labels on it.
#      joined_to_A+B+C   the "Joined" columns: the readout is fitted on the joined seen set and scored on the
#                   joined seen set, and on the joined unseen set (strict again).
#    Table columns: class macro F1 (class/mean) and the share of stars within 10 % of the period (logp).
#    A card whose JSON exists is skipped (FORCE=1 makes it again), so the job can be submitted again.
#    With SPLIT=validation the probe's epoch is picked on a tenth of the fit train stars (card_xsurvey).
# Every model of the table must get the same call (same SEEN, UNSEEN, SPLIT): the stars scored depend on the
# data only (a star needs one valid window), so they are the same for every model of one encoder input.
#
# Settings (environment):
#   DATA      the folder with ZTFxPC, ASASSNxPC, ... (default: the shared new-split folder on Delta AI)
#   SEEN      the surveys the encoder was trained on (default "ZTF ASASSN CSS")
#   UNSEEN    the surveys it never saw (default "ATLAS LINEAR")
#   SPLIT     validation (default) or test
#   MAX_ROWS  rows per split for a quick smoke run; caches and results get the tag "_rowsN"
#   EPOCHS    probe epochs (default 40; 2 with MAX_ROWS)
#   ENC_ARGS  extra flags for experiments.eval.encode;  CARD_ARGS  extra flags for experiments.eval.card_xsurvey
#   VENV      the python environment (default .venv; without a .venv folder, /projects/bfrf/hibb/romae-lc/.venv)
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/work/hdd/bfrf/StarEmbed-shared/data/PC_matches}
SEEN=${SEEN:-ZTF ASASSN CSS}
UNSEEN=${UNSEEN:-ATLAS LINEAR}
SPLIT=${SPLIT:-validation}
case "$SPLIT" in validation|test) ;; *) echo "SPLIT must be validation or test"; exit 2 ;; esac
ROWS=""; TAG=""
if [ -n "${MAX_ROWS:-}" ]; then ROWS="--max-rows $MAX_ROWS"; TAG="_rows$MAX_ROWS"; fi
EPOCHS=${EPOCHS:-$([ -n "${MAX_ROWS:-}" ] && echo 2 || echo 40)}
OUT=experiments/results/survey_table
mkdir -p $OUT
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/survey_table.sh RUN [RUN ...]"; exit 2; fi
JS=$(echo $SEEN | tr ' ' '+')     # the joined seen set: one row per star with the points of every seen survey
JU=$(echo $UNSEEN | tr ' ' '+')   # the joined unseen set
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
    scored() { [ "$SPLIT" = test ] && tcache "$1" || cache "$1"; }
    src() { local out="" p; for p in ${1//+/ }; do out="${out:+$out+}$DATA/${p}xPC"; done; echo "$out"; }  # A+B: the joined set
    # 1. the caches
    for s in $SEEN $UNSEEN $JS $JU; do
        [ -f "$(cache $s)" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$(src $s)" --surveys all $ROWS --out "$(cache $s)" ${ENC_ARGS:-} || st=$?
        if [ "$SPLIT" = test ]; then
            [ -f "$(tcache $s)" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$(src $s)" --surveys all --splits test $ROWS --out "$(tcache $s)" ${ENC_ARGS:-} || st=$?
        fi
    done
    # 2. the cards. card FITNAME SCORE FIT...: the readout is fitted on the caches FIT... (one row per star and cache)
    card() {
        local fname=$1 score=$2 fits="" f; shift 2
        for f in "$@"; do fits="$fits $(cache $f)"; done
        local nm="${name}${TAG}_${SPLIT}_${fname}_to_${score}"
        if [ -f "$OUT/$nm.json" ] && [ "${FORCE:-0}" != 1 ]; then echo "$OUT/$nm.json exists: skipped"; return 0; fi
        python -m experiments.eval.card_xsurvey --fit $fits --score "$(scored $score)" --score-split "$SPLIT" \
            --out "$OUT" --name "$nm" --epochs "$EPOCHS" ${CARD_ARGS:-} || st=$?
    }
    for x in $SEEN $UNSEEN; do
        card own "$x" "$x"
        card seen "$x" $SEEN
    done
    card joined "$JS" "$JS"
    card joined "$JU" "$JS"
done
echo "exit $st"
exit $st
