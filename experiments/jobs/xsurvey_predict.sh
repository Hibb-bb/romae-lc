#!/bin/bash
#SBATCH --job-name=xsurvey-predict
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=02:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# Cross-survey prediction (the band mode of experiments.eval.card_forecast): the model sees the points of
# one survey and predicts what another survey measured, at that survey's own times. Submit from the repo root.
#   sbatch experiments/jobs/xsurvey_predict.sh RUN [RUN ...]
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
# Pairs per run (a pair needs points of both surveys in the same window, so in the same years):
#   see ZTF g r i  -> hide g_ASASSN     same colour, other survey
#   see g_ASASSN   -> hide g_ZTF        the same, the other way round
#   see V_ASASSN   -> hide o_ATLAS      other colour, other survey (ASAS-SN V is the only survey here that
#                                       observed in the ATLAS years)
#   see g_ZTF      -> hide r_ZTF        other band, same survey (the reference: what a hidden band costs
#                                       without a change of survey)
#   see half of g_ZTF -> hide the other half; the same for g_ASASSN   (same band: the time part alone)
# ZTF -> ATLAS cannot be asked in this data: the ATLAS points end about 500 days before the first ZTF point.
# A pair whose result file exists is skipped.
# Rows of each table: the predicted latent, the target latent (ceiling of the decoder), the window mean, a
# Fourier fit on the visible points at the model's own frequency and at the catalogue frequency.
# -> experiments/results/xsurvey_predict/NAME<TAG>.json
#
# Settings (environment):
#   DATA   a data set with both surveys (default the new-split /projects/bfrf/data/PC_matches_v2/ZTF-ATLAS-ASASSN-min2)
#   SPLIT  the split scored (default validation; test only once, at the end);  FIT  the split of the decoder stars (train)
#   N_STARS  stars scored (default 0 = all);  TAG  added to the file name;  CARD_ARGS  extra flags for card_forecast
#   PAIRS  only these pairs, by their names below (default all)
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/projects/bfrf/data/PC_matches_v2/ZTF-ATLAS-ASASSN-min2}
SPLIT=${SPLIT:-validation}
OUT=experiments/results/xsurvey_predict
mkdir -p $OUT
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    name=$(basename "$(dirname "$ck")")${TAG:-}
    common() { echo --ckpts "$ck" --data "$DATA" --split "$SPLIT" --fit-split "${FIT:-train}" --n-fit 1000 --n-stars ${N_STARS:-0} --stride 1.0 ${CARD_ARGS:-}; }
    pair() {  # pair TAG HIDE SEE...
        local tag=$1 hide=$2; shift 2
        [ -n "${PAIRS:-}" ] && [[ " $PAIRS " != *" $tag "* ]] && return
        [ -s "$OUT/${name}_$tag.json" ] && { echo "===== $name: $tag exists, skipped"; return; }
        echo "===== $name: $tag (hide $hide, see $*)"
        python -m experiments.eval.card_forecast $(common) --hide-bands $hide --see-bands "$@" --out "$OUT/${name}_$tag.json" || st=$?
    }
    pair ztf_to_asassn_g g_ASASSN g_ZTF r_ZTF i_ZTF
    pair asassn_g_to_ztf_g g_ZTF g_ASASSN
    pair asassn_v_to_atlas_o o_ATLAS V_ASASSN
    pair ztf_g_to_ztf_r r_ZTF g_ZTF
    CARD_ARGS="${CARD_ARGS:-} --hide-share 0.5" pair ztf_g_half g_ZTF g_ZTF
    CARD_ARGS="${CARD_ARGS:-} --hide-share 0.5" pair asassn_g_half g_ASASSN g_ASASSN
done
echo "exit $st"
exit $st
