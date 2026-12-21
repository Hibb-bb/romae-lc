#!/bin/bash
#SBATCH --job-name=xsurvey_unseen
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=12:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The unseen-survey card of one or more runs on the new split: the encoder was trained on the SEEN surveys;
# how good are its features on the light curves of a survey it never saw? Scored on the VALIDATION stars
# (card_xsurvey --score-split validation); the test stars are not touched. Submit from the repo root.
#   sbatch experiments/jobs/xsurvey_unseen.sh RUN [RUN ...]
#   sbatch --export=ALL,MAX_ROWS=300 experiments/jobs/xsurvey_unseen.sh RUN      (a quick smoke run)
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
#
# For each run:
# 1. One latent cache per survey (train + validation), next to the checkpoint: latents_v2_SURVEY.pt, from the
#    data folder DATA/SURVEYxPC. A cache that exists is not made again. Each encode prints how many stars
#    have at least one valid window.
# 2. The cards -> experiments/results/xsurvey_unseen/RUN_FIT_to_SCORE[_same_OTHER].json. With S the seen
#    surveys joined by "+" (one row per star and survey in the fit) and U an unseen survey:
#      S -> each seen survey         the seen numbers
#      S -> U                        the strict readout: fitted on the seen surveys, applied to U as it is.
#                                    Also retrieval of the same star and the survey probe, against SAME.
#      U -> U                        the readout fitted on U itself (same frozen encoder)
#      S -> U    only stars in SAME  \  the same-star pair: the same stars, once seen through U and once
#      S -> SAME only stars in U     /  through the seen survey SAME
#      U -> U    only stars in SAME
#      S -> U    with --align centre, spread, rotation   the strict readout after the latents of U are moved
#                                    with U's own train stars and no labels (see card_xsurvey). The rotation
#                                    uses the train stars that U and SAME both have; it needs at least as
#                                    many of them as the latent is wide, so it fails in a MAX_ROWS smoke run.
#    A card whose JSON exists is skipped (FORCE=1 makes it again), so the job can be submitted again.
#
# Settings (environment):
#   DATA      the folder with ZTFxPC, ASASSNxPC, ... (default: the shared new-split folder on Delta AI)
#   SEEN      the surveys the encoder was trained on (default "ZTF ASASSN CSS")
#   UNSEEN    the surveys it never saw (default "ATLAS LINEAR")
#   SAME      the seen survey of the same-star pair, retrieval and the survey probe (default ZTF)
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
SAME=${SAME:-ZTF}
ROWS=""; TAG=""
if [ -n "${MAX_ROWS:-}" ]; then ROWS="--max-rows $MAX_ROWS"; TAG="_rows$MAX_ROWS"; fi
EPOCHS=${EPOCHS:-$([ -n "${MAX_ROWS:-}" ] && echo 2 || echo 40)}
OUT=experiments/results/xsurvey_unseen
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/xsurvey_unseen.sh RUN [RUN ...]"; exit 2; fi
S=$(echo $SEEN | tr ' ' '+')
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    dir=$(dirname "$ck")
    name=$(basename "$dir")
    cache() { echo "$dir/latents_v2_${1}${TAG}.pt"; }
    # 1. the caches
    for s in $SEEN $UNSEEN; do
        [ -f "$(cache $s)" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA/${s}xPC" --surveys all $ROWS --out "$(cache $s)" ${ENC_ARGS:-} || st=$?
    done
    # 2. the cards. card FIT SCORE [ONLY] [ALIGN]: FIT is one survey or "A+B"; ONLY: score only the stars that
    #    survey also has ("" for all); ALIGN: the --align kind.
    card() {
        local fits="" f pair=$SAME only="" tag="" al=${4:-none}
        for f in ${1//+/ }; do fits="$fits $(cache $f)"; done
        [ "$2" = "$SAME" ] && pair=${3:-}
        [ -n "${3:-}" ] && { only="--test-ids-from $(cache $3)"; tag="_same_$3"; }
        [ "$al" != none ] && tag="${tag}_align_$al"
        local nm="${name}${TAG}_${1}_to_${2}${tag}"
        if [ -f "$OUT/$nm.json" ] && [ "${FORCE:-0}" != 1 ]; then echo "$OUT/$nm.json exists: skipped"; return 0; fi
        python -m experiments.eval.card_xsurvey --fit $fits --score "$(cache $2)" --score-split validation \
            ${pair:+--pair-cache "$(cache $pair)"} $only --align "$al" --out "$OUT" \
            --name "$nm" --epochs "$EPOCHS" ${CARD_ARGS:-} || st=$?
    }
    for s in $SEEN; do card "$S" "$s"; done
    for u in $UNSEEN; do
        card "$S" "$u"
        card "$u" "$u"
        card "$S" "$u" "$SAME"
        card "$S" "$SAME" "$u"
        card "$u" "$u" "$SAME"
        for al in centre spread rotation; do card "$S" "$u" "" "$al"; done
    done
done
echo "exit $st"
exit $st
