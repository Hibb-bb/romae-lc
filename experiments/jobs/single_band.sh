#!/bin/bash
#SBATCH --job-name=single_band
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
# The single-band test: does training on several surveys help most when the model is given ONE band?
# The guess: one band is not enough to tell some stars apart (the colour is missing), and a model trained to
# predict other bands and surveys keeps the small details of a one-band curve that go with the colour.
# Scored on the VALIDATION stars; the test stars are not touched. Submit from the repo root.
#   sbatch experiments/jobs/single_band.sh RUN [RUN ...]
#   sbatch --export=ALL,MAX_ROWS=300,N_STARS=40,N_FIT=80 experiments/jobs/single_band.sh RUN   (a quick smoke run)
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
# Give it the model trained on SURVEY alone and the model trained on several surveys, e.g.
#   sbatch experiments/jobs/single_band.sh enc_ln4pact_s02_p2_ztf enc_ln4pact_s02_p2_zac
#
# For each run, on the stars of SURVEY (default ZTF):
# 1. Latent caches next to the checkpoint: latents_v2_SURVEY.pt (every band; the cache of xsurvey_unseen.sh,
#    used again if it exists) and latents_v2_SURVEY_only_BAND.pt for each band of BANDS (the encoder is given
#    only the points of that band; the scaling is per band, so the values are the same as with all bands).
# 2. Class and period cards (card_xsurvey, the readout fitted on the same kind of input it is scored on),
#    -> experiments/results/single_band/RUN_SURVEY_all.json and RUN_SURVEY_only_BAND.json. Every card scores
#    the same stars: those with a valid window in every cache of the run.
#    How to read: gain = (several-survey model) - (one-survey model), once with all bands and once per single
#    band. The guess says the gain is larger with a single band. The two models must be scored on the same
#    stars to be compared exactly; a star without a valid window in one band drops out for both alike, since
#    the windows depend on the data and not on the model.
# 3. One band predicts the other (the band mode of card_forecast): the model sees every point of one band and
#    predicts the other band at its own times, -> experiments/results/single_band/RUN_pred_SEE_to_HIDE.json;
#    and the reference with the same band on both sides (half the points hidden): RUN_pred_BAND_half.json.
#    How to read: the row of the predicted latent against the row of the target latent (the ceiling) and the
#    same-band reference. Close to the reference: one band mostly decides the other, the problem is well
#    defined. Far below: much of the other band cannot be known from one band.
# A cache or a result that exists is skipped (FORCE=1 makes the results again).
#
# Settings (environment):
#   DATA      the folder with ZTFxPC, ... (default: the shared new-split folder on Delta AI)
#   SURVEY    the survey scored (default ZTF);  BANDS  its bands tested one at a time (default "g_ZTF r_ZTF")
#   MAX_ROWS  rows per split for a quick smoke run; caches and results get the tag "_rowsN"
#   EPOCHS    probe epochs (default 40; 2 with MAX_ROWS)
#   N_STARS   stars scored in part 3 (default 0 = all);  N_FIT  stars of its decoder (default 1000)
#   PARTS     which parts run (default "cards predict")
#   ENC_ARGS, CARD_ARGS, PRED_ARGS  extra flags for encode, card_xsurvey, card_forecast
#   VENV      the python environment (default .venv; without a .venv folder, /projects/bfrf/hibb/romae-lc/.venv)
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/work/hdd/bfrf/StarEmbed-shared/data/PC_matches}
SURVEY=${SURVEY:-ZTF}
BANDS=${BANDS:-g_ZTF r_ZTF}
PARTS=${PARTS:-cards predict}
ROWS=""; TAG=""
if [ -n "${MAX_ROWS:-}" ]; then ROWS="--max-rows $MAX_ROWS"; TAG="_rows$MAX_ROWS"; fi
EPOCHS=${EPOCHS:-$([ -n "${MAX_ROWS:-}" ] && echo 2 || echo 40)}
OUT=experiments/results/single_band
mkdir -p $OUT
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/single_band.sh RUN [RUN ...]"; exit 2; fi
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    dir=$(dirname "$ck")
    name=$(basename "$dir")
    all="$dir/latents_v2_${SURVEY}${TAG}.pt"
    one() { echo "$dir/latents_v2_${SURVEY}_only_${1}${TAG}.pt"; }
    if [[ " $PARTS " == *" cards "* ]]; then
        # 1. the caches
        [ -f "$all" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA/${SURVEY}xPC" --surveys all $ROWS --out "$all" ${ENC_ARGS:-} || st=$?
        caches="$all"
        for b in $BANDS; do
            [ -f "$(one $b)" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA/${SURVEY}xPC" --surveys all --bands $b $ROWS --out "$(one $b)" ${ENC_ARGS:-} || st=$?
            caches="$caches $(one $b)"
        done
        # 2. the cards, all on the stars that every cache has
        card() {  # card CACHE TAG
            local nm="${name}${TAG}_${SURVEY}_$2"
            if [ -f "$OUT/$nm.json" ] && [ "${FORCE:-0}" != 1 ]; then echo "$OUT/$nm.json exists: skipped"; return 0; fi
            python -m experiments.eval.card_xsurvey --fit "$1" --score "$1" --score-split validation --test-ids-from $caches \
                --out "$OUT" --name "$nm" --epochs "$EPOCHS" ${CARD_ARGS:-} || st=$?
        }
        card "$all" all
        for b in $BANDS; do card "$(one $b)" "only_$b"; done
    fi
    if [[ " $PARTS " == *" predict "* ]]; then
        # 3. one band predicts the other, and the same-band reference
        pred() {  # pred TAG HIDE SEE [extra flags]
            local tag=$1 hide=$2 see=$3; shift 3
            local f="$OUT/${name}${TAG}_pred_$tag.json"
            if [ -s "$f" ] && [ "${FORCE:-0}" != 1 ]; then echo "$f exists: skipped"; return 0; fi
            echo "===== $name: $tag (hide $hide, see $see)"
            python -m experiments.eval.card_forecast --ckpts "$ck" --data "$DATA/${SURVEY}xPC" --split validation --fit-split train \
                --n-fit ${N_FIT:-1000} --n-stars ${N_STARS:-0} --stride 1.0 --hide-bands $hide --see-bands $see "$@" ${PRED_ARGS:-} --out "$f" || st=$?
        }
        for hide in $BANDS; do
            for see in $BANDS; do
                if [ "$hide" = "$see" ]; then pred "${see}_half" $hide $see --hide-share 0.5; else pred "${see}_to_${hide}" $hide $see; fi
            done
        done
    fi
done
echo "exit $st"
exit $st
