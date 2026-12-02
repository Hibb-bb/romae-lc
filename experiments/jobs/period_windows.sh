#!/bin/bash
#SBATCH --job-name=period-windows
#SBATCH --account=p32593
#SBATCH --partition=gengpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=04:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The sparse period test, model side (experiments.eval.period_windows). Submit from the repo root.
#   sbatch experiments/jobs/period_windows.sh RUN [RUN ...]
#   sbatch --export=ALL,SURVEYS=ATLAS,DATA=/projects/bfrf/data/PC_matches/ZTF-ATLAS-ASASSN-min2 experiments/jobs/period_windows.sh RUN
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
#
# It writes, in experiments/results/period_windows/ :
#   points_SPLIT_SURVEYS.parquet        the chosen points of every (star, N), raw units
#   model_RUN_SPLIT_SURVEYS.parquet     the candidate periods of every run on exactly these points
# A points file that is there is read, not made again, so every run gets the same points.
# The file name holds only SPLIT, SURVEYS, MAX_STARS and LABEL. If the file was made with other
# settings (another DATA, NS, window, seed, ...), the job STOPS and says what differs. Then
# give the new settings their own files with LABEL (use the same LABEL for period/jobs/points.sh),
# or set ARGS="--fresh" to make the points again (then every model file and the classical
# file with this name are out of date and must be made again).
# Then run the classical tools and the tables on the same points:
#   sbatch period/jobs/points.sh        (see the top of that script)
#
# Settings (environment):
#   SURVEYS     surveys to use, with spaces (default ZTF; "all" = every band of the data root)
#   DATA        the data root (default: the first checkpoint's)
#   SPLIT       train, validation or test (default test)
#   NS          the numbers of points, with spaces (default "16 24 32 48 64 96 128 all")
#   NORM        points or pooled (default points; see the top of experiments/eval/period_windows.py)
#   MAX_STARS   use only the first stars (a quick try). The files then get the tag "_starsN".
#   ARGS        extra flags for experiments.eval.period_windows (for example "--k 20", "--fresh")
#   LABEL       an extra word in the file names, for example LABEL=min2 for another data root
#   VENV        the python environment (default .venv; without a .venv folder, /projects/bfrf/hibb/romae-lc/.venv)
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
# A machine without /projects/bfrf (Quest) keeps the PC_matches sets elsewhere; experiments/data.py
# reads PC_MATCHES. Set it yourself to override.
[ -d /projects/bfrf/data/PC_matches ] || export PC_MATCHES=${PC_MATCHES:-/projects/b1094/StarEmbed/data/PC_matches}
source "${VENV:-.venv}/bin/activate"
if [ $# -eq 0 ]; then
    echo "usage: sbatch experiments/jobs/period_windows.sh RUN [RUN ...]"; exit 2
fi
ckpts=()
for r in "$@"; do
    case "$r" in
        *.pt) ckpts+=("$r") ;;
        *) ckpts+=("experiments/runs/$r/mae.pt") ;;
    esac
done
SURVEYS=${SURVEYS:-ZTF}
SPLIT=${SPLIT:-test}
TAG=$(echo "$SURVEYS" | tr ' ' '-')
[ -n "${MAX_STARS:-}" ] && TAG=${TAG}_stars$MAX_STARS
[ -n "${LABEL:-}" ] && TAG=${TAG}_$LABEL
OUT=experiments/results/period_windows
args=(--ckpts "${ckpts[@]}" --surveys $SURVEYS --split "$SPLIT" --norm "${NORM:-points}"
      --out-dir "$OUT" --points "$OUT/points_${SPLIT}_${TAG}.parquet" --strict-points)
[ -n "${DATA:-}" ] && args+=(--data "$DATA")
[ -n "${NS:-}" ] && args+=(--ns $NS)
[ -n "${MAX_STARS:-}" ] && args+=(--max-stars "$MAX_STARS")
st=0
python -m experiments.eval.period_windows "${args[@]}" ${ARGS:-} || st=$?
echo "exit $st"
exit $st
