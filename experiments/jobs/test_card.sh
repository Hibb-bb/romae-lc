#!/bin/bash
#SBATCH --job-name=test-card
#SBATCH --account=p32593
#SBATCH --partition=gengpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=10:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The test card of one or more runs (experiments.eval.test_card): latent caches, then the class, period,
# phase and forecast cards -> experiments/results/test_card/RUN.json. Submit from the repo root.
#   sbatch experiments/jobs/test_card.sh RUN [RUN ...]      (experiments/jobs/train.sh also calls it)
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
# A card that is already in the JSON is skipped, so the job can be submitted again after a time-out.
# Afterwards, "python -m experiments.eval.summary" prints one table over all runs.
#
# Settings (environment):
#   RF=1            also the random-forest reference (-> experiments/results/classify_rf_RUN)
#   PERIOD_PROBE=1  also the period read-outs on VALIDATION (experiments.period_probe -> experiments/results/period_enc_RUN)
#   CARD_ARGS       extra flags for experiments.eval.test_card (e.g. "--cards class period", "--force")
#   VENV            the python environment (default .venv; without a .venv folder, /projects/bfrf/hibb/romae-lc/.venv)
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
# A checkout without its own .venv (this branch before the merge) uses the main checkout's.
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
# A machine without /projects/bfrf (Quest) keeps the PC_matches sets elsewhere; experiments/data.py
# reads PC_MATCHES. Set it yourself to override.
[ -d /projects/bfrf/data/PC_matches ] || export PC_MATCHES=${PC_MATCHES:-/projects/b1094/StarEmbed/data/PC_matches}
source "${VENV:-.venv}/bin/activate"
RF_FLAG=""
[ "${RF:-0}" = 1 ] && RF_FLAG="--rf"
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    name=$(basename "$(dirname "$ck")")
    python -m experiments.eval.test_card --ckpt "$ck" $RF_FLAG ${CARD_ARGS:-} || st=$?
    if [ "${PERIOD_PROBE:-0}" = 1 ]; then
        python -m experiments.period_probe --latents "$(dirname "$ck")/latents.pt" --out "experiments/results/period_enc_$name" \
            --n-ls 50 --no-fold --device cuda --bins 2400 || st=$?
    fi
done
echo "exit $st"
exit $st
