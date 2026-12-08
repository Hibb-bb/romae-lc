#!/bin/bash
#SBATCH --job-name=cepheids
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
# The periods of every Cepheid with a ZTF light curve (Chen et al. 2020 and ZTFxPC), searched again:
#   1. the data set (experiments.make_cepheids), if it is not there yet
#   2. candidates from the latent spectrum of our model, on whole light curves (experiments.eval.period_whole)
#   3. candidates from the classical tools on the same points (period.run_points)
#   4. a fine search on the light curve around every candidate and the catalogue period (period.fine)
# Submit from the repo root:   sbatch experiments/jobs/cepheids.sh [RUN]      (default run: enc_ln2)
# It writes experiments/results/cepheids/cepheid_periods.csv and .json. A step that is done is not run again.
set -uo pipefail
export OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
RUN=${1:-enc_ln2}
DATA=${CEP_DATA:-/projects/bfrf/hibb/cepheids/CEP-ZTF-v0}
DIR=experiments/results/period_windows
OUT=experiments/results/cepheids
POINTS=$DIR/points_test_ZTF_cep_whole.parquet
CLASSICAL=period/results/classical_test_ZTF_cep_whole.parquet
mkdir -p "$OUT" period/logs
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ ! -f "$DATA/dataset_dict.json" ]; then
    .venv/bin/python -m experiments.make_cepheids --out "$DATA" || { echo "STOP: the data set was not made"; exit 1; }
fi
if [ ! -f "$DIR/model_${RUN}_avg_test_ZTF_cep_whole.parquet" ]; then
    .venv/bin/python -m experiments.eval.period_whole --ckpts "experiments/runs/$RUN/mae.pt" --data "$DATA" --surveys ZTF \
        --split test --label cep ${WHOLE_ARGS:-} || { echo "STOP: the model step failed"; exit 1; }
fi
ls -la $DIR/*_test_ZTF_cep_whole.parquet
if [ ! -f "$CLASSICAL" ]; then
    period/.venv/bin/python -m period.run_points --points "$POINTS" --out "$CLASSICAL" --bands merge --backend gpu --nifty-backend gpu \
        --methods "${METHODS:-nifty_ls,mhaov,pdm,ce,ls_double}" || echo "NOTE: the classical tools did not finish; the fine search goes on without them."
fi
CANDS="$DIR/model_${RUN}_avg_test_ZTF_cep_whole.parquet"
[ -f "$CLASSICAL" ] && CANDS="$CLASSICAL $CANDS"
st=0
.venv/bin/python -m period.fine $CANDS --points "$POINTS" --out "$OUT/cepheid_periods.csv" --extra "$OUT/cepheids.csv" ${FINE_ARGS:-} || st=$?
echo "exit $st"
exit $st
