#!/bin/bash
#SBATCH --job-name=window-lengths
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
# One encoder at the window lengths of the evaluation rule (docs/PLAN.md): the states of the train and
# validation stars at every length, then a quick class and period read on each (experiments.eval.window_lengths).
#   sbatch experiments/jobs/window_lengths.sh RUN [RUN ...]      RUN: a run name, or the path of a checkpoint
# -> $DEST/NAME<TAG>_wDAYS.pt (kept; skipped when there) and experiments/results/window_lengths/NAME<TAG>.json
# Settings (environment): WINDOWS (default "100 250 1000"), DATA (default the new-split ZTFxPC), TAG (default
# _v2), STRIDE (default 0.5), DEST (default /work/hdd/bfrf/hibb/latents).
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/projects/bfrf/data/PC_matches_v2/ZTFxPC}
DEST=${DEST:-/work/hdd/bfrf/hibb/latents}
TAG=${TAG-_v2}
mkdir -p "$DEST" experiments/results/window_lengths
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    name=$(basename "$(dirname "$ck")")$TAG
    files=()
    for w in ${WINDOWS:-100 250 1000}; do
        echo "===== $name: window $w d"
        f="$DEST/${name}_w$w.pt"
        [ -f "$f" ] || python -m experiments.eval.encode --ckpt "$ck" --out "$f" --data "$DATA" --window "$w" --stride "${STRIDE:-0.5}" \
            --splits train validation --workers 8 --device cuda || st=$?
        [ -f "$f" ] && files+=("$f")
    done
    echo "===== $name: read"
    CUDA_VISIBLE_DEVICES= python -m experiments.eval.window_lengths --latents "${files[@]}" --out "experiments/results/window_lengths/$name.json" || st=$?
done
echo "exit $st"
exit $st
