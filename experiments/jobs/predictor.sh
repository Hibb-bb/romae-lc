#!/bin/bash
#SBATCH --job-name=predictor
#SBATCH --account=p32234
#SBATCH --partition=gengpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110g
#SBATCH --time=06:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The predictor alone on a frozen encoder (recipes pred_a1 .. pred_a4), then the forecast cards on VALIDATION
# stars. Submit from the repo root.
#   sbatch --job-name=pred_a1 experiments/jobs/predictor.sh pred_a1 [extra flags of experiments.train]
# The #SBATCH lines above are for Quest (gengpu, --gres). On the GH200 cluster use instead:
#   --account=bfrf-dtai-gh --partition=ghx4 --gpus-per-node=1   (Quest's submit filter rejects --gpus-per-node)
# -> experiments/runs/NAME/ and experiments/results/predictor/NAME_{tail10,gap0.3,pgap0.2,g_to_r}.json
# Settings (environment):
#   INIT   the frozen run's checkpoint (default enc_ln4ka's, under the cluster's own scratch)
#   DATA   its data (the ZTFxPC that INIT was trained on); OUT the run folder; BUDGET seconds of training (default 16000)
#   CARDS  1 (default): the cards after the training; 0: training only. BASE=1 also scores INIT itself (once).
#   RES    where the cards go (default experiments/results/predictor). A card that is already there is kept,
#          so point RES at a fresh folder to score a checkpoint again instead of removing the old cards.
set -uo pipefail
export HF_DATASETS_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
NAME=${1:?a recipe name: pred_a1 .. pred_a4}; shift
# A machine without /work/hdd/bfrf (Quest) keeps the frozen run and the data elsewhere; the defaults
# below are the Delta ones. Set INIT and DATA yourself to override.
if [ -d /work/hdd/bfrf/hibb ]; then
    INIT=${INIT:-/work/hdd/bfrf/hibb/scratch/hf_runs/enc_ln4ka/mae.pt}
    DATA=${DATA:-/projects/bfrf/data/PC_matches_v2/ZTFxPC}
else
    INIT=${INIT:-experiments/runs/enc_ln4ka/mae.pt}
    DATA=${DATA:-/projects/b1094/StarEmbed/data/PC_matches/ZTFxPC}
fi
OUT=${OUT:-experiments/runs/$NAME}
RES=${RES:-experiments/results/predictor}
mkdir -p $RES
st=0
if [ ! -f "$OUT/DONE" ]; then
    python -m experiments.train --recipe "experiments/recipes/$NAME.toml" --out "$OUT" --data "$DATA" --jepa-init "$INIT" \
        --workers 8 --pin-memory --eval-every 2500 --ckpt-every 500 --time-budget "${BUDGET:-16000}" --wandb "$@" || st=$?
    echo "training exit $st"
fi
[ "${CARDS:-1}" = 1 ] && [ -f "$OUT/DONE" ] || exit $st
cards() {  # cards TAG CKPT
    local tag=$1 ck=$2
    c() { [ -s "$RES/${tag}_$1.json" ] || python -m experiments.eval.card_forecast --ckpts "$ck" --data "$DATA" --split validation \
              --fit-split train --n-fit 1000 --n-stars 0 --stride 1.0 "${@:2}" --out "$RES/${tag}_$1.json" || st=$?; }
    echo "===== $tag tail10";  c tail10
    echo "===== $tag gap0.3";  c gap0.3 --gap-share 0.3
    echo "===== $tag pgap0.2"; c pgap0.2 --phase-gap 0.2
    echo "===== $tag g_to_r";  c g_to_r --hide-bands r_ZTF --see-bands g_ZTF
}
[ "${BASE:-0}" = 1 ] && cards "$(basename "$(dirname "$INIT")")" "$INIT"
cards "$NAME" "$OUT/mae.pt"
echo "exit $st"
exit $st
