#!/bin/bash
#SBATCH --job-name=period-points
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=08:00:00
#SBATCH --output=period/logs/%x-%j.out
#SBATCH --error=period/logs/%x-%j.err
# The sparse period test, classical side: the classical tools on the points file
# (period.run_points), then the tables by N for them and for our model (period.score).
# Run it AFTER experiments/jobs/period_windows.sh, which writes the points file and the
# candidates of the model. Submit from the repo root:
#   mkdir -p period/logs
#   sbatch period/jobs/points.sh
#   sbatch --export=ALL,SURVEYS=ATLAS period/jobs/points.sh
#
# It reads   experiments/results/period_windows/points_SPLIT_SURVEYS.parquet
#            experiments/results/period_windows/model_*_SPLIT_SURVEYS.parquet   (every run that is there)
# A model file that is there but was made from other points (for example before the points
# were made again with ARGS="--fresh") is named in the log with "WARNING: OTHER POINTS" and
# left out. The classical file is checked the same way. Pieces of an earlier classical run
# on other points stop the run; then set RUN_ARGS="--fresh".
# It writes  period/results/classical_SPLIT_SURVEYS.parquet     the candidates of the classical tools
#            period/results/sparse_SPLIT_SURVEYS.json and .png  the tables and the figure
#
# The rows are small (at most 256 points, about 62,000 frequencies), so everything runs on
# the CPU. A job that is killed keeps its rows; submit it again and it goes on.
#
# Settings (environment):
#   SURVEYS, SPLIT, MAX_STARS, LABEL   as for experiments/jobs/period_windows.sh (they give the file names)
#   POINTS      the points file (default: the name above)
#   MODELS      candidates files of the model, with spaces (default: every model_*_SPLIT_SURVEYS.parquet)
#   METHODS     comma list (default: nifty_ls,ls_offset,nifty_ls_n2,mhaov,pdm,ce,bls,ls_double,
#               ls_offset_double,prior,prior_class). ls_offset is Lomb-Scargle with a free offset
#               per band; it is the one to compare with the model at N = 16.
#               Add fpw,fpw5 for Fast Periodicity Weighting (20 and 5 phase bins; CPU, one core).
#   BANDS       merge or split (default merge: all bands as one series, so every point is used)
#   BACKEND     cpu or gpu for the cuPeriod methods (default cpu)
#   NIFTY_BACKEND  cpu or gpu for the nifty-ls methods (default cpu)
#   For whole light curves (experiments/jobs/period_whole.sh): LABEL=whole BACKEND=gpu NIFTY_BACKEND=gpu
#   RUN_ARGS    extra flags for period.run_points (for example "--double-threshold 3")
#   SCORE_ARGS  extra flags for period.score
#   MISMATCH    what to do with a candidates file that was NOT made from this points file
#               (period.score compares the hash of the points in the notes of each file):
#               skip (default here): leave it out, make the tables of the others, end with exit 3;
#               stop: no tables, exit 2;  keep: score it anyway (not like for like)
#   SUFFIX      a word added to the names of the files this job writes, so a run of more methods
#               (for example SUFFIX=fpw METHODS=fpw,fpw5) does not replace the first classical file
#   EXTRA       more candidates files to score with it (for example the first classical file)
#   SCORE_ONLY  1: do not run the classical tools again, only the tables
N=${SLURM_CPUS_PER_TASK:-16}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N NUMBA_NUM_THREADS=$N PYTHONUNBUFFERED=1
source period/.venv/bin/activate

SURVEYS=${SURVEYS:-ZTF}
SPLIT=${SPLIT:-test}
TAG=$(echo "$SURVEYS" | tr ' ' '-')
[ -n "${MAX_STARS:-}" ] && TAG=${TAG}_stars$MAX_STARS
[ -n "${LABEL:-}" ] && TAG=${TAG}_$LABEL
DIR=experiments/results/period_windows
POINTS=${POINTS:-$DIR/points_${SPLIT}_${TAG}.parquet}
OUT=period/results/classical_${SPLIT}_${TAG}${SUFFIX:+_$SUFFIX}.parquet
if [ ! -f "$POINTS" ]; then
    echo "STOP: no points file $POINTS. Run experiments/jobs/period_windows.sh first."
    echo "exit 2"; exit 2
fi
MODELS=${MODELS:-$(ls $DIR/model_*_${SPLIT}_${TAG}.parquet 2>/dev/null | tr '\n' ' ')}
[ -z "$MODELS" ] && echo "NOTE: no candidates file of the model for $SPLIT $TAG; only the classical tools are scored."

st=0
if [ "${SCORE_ONLY:-0}" != 1 ]; then
    python -m period.run_points --points "$POINTS" --out "$OUT" --bands "${BANDS:-merge}" \
        --backend "${BACKEND:-cpu}" --nifty-backend "${NIFTY_BACKEND:-cpu}" ${METHODS:+--methods "$METHODS"} ${RUN_ARGS:-} || st=$?
fi
if [ $st = 0 ]; then
    python -m period.score "$OUT" ${EXTRA:-} $MODELS --points "$POINTS" \
        --mismatch "${MISMATCH:-skip}" --out "period/results/sparse_${SPLIT}_${TAG}${SUFFIX:+_$SUFFIX}.json" ${SCORE_ARGS:-} || st=$?
    [ $st = 3 ] && echo "The tables were made, but at least one candidates file was left out (see WARNING: OTHER POINTS above)."
    [ $st = 2 ] && echo "No tables: see STOP above."
else
    echo "The run did not finish. Rows written so far are in $OUT.parts/ . Submit the same job again to go on."
fi
echo "exit $st"
exit $st
