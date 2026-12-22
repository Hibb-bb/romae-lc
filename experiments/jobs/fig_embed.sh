#!/bin/bash
#SBATCH --job-name=fig_embed
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=02:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The pictures of the embedding (experiments.eval.fig_embed) of one or more runs, from the latent caches
# that xsurvey_unseen.sh made next to the checkpoint (latents_v2_SURVEY.pt). Validation stars. No GPU work.
#   sbatch experiments/jobs/fig_embed.sh RUN [RUN ...]
# Per run: the figures without and with each survey's own mean taken off (--centre), in
# experiments/results/figures/embed/. See docs/FIGURES.md for what each figure is for.
# Settings (environment):
#   SURVEYS   the surveys, in the order they are added (default "ZTF ASASSN CSS"; at most three)
#   FIGS      default "gradient class survey nuisance neighbours" (neighbours needs the data folders of the caches)
#   FIG_ARGS  extra flags, e.g. "--classes EW/EB EA RRAB" or "--method tsne"
#   VENV      the python environment (default .venv; without a .venv folder, /projects/bfrf/hibb/romae-lc/.venv)
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1 CUDA_VISIBLE_DEVICES=
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
SURVEYS=${SURVEYS:-ZTF ASASSN CSS}
FIGS=${FIGS:-gradient class survey nuisance neighbours}
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/fig_embed.sh RUN [RUN ...]"; exit 2; fi
st=0
for r in "$@"; do
    case "$r" in
        *.pt) dir=$(dirname "$r") ;;
        *) dir=experiments/runs/$r ;;
    esac
    name=$(basename "$dir")
    caches=""
    for s in $SURVEYS; do caches="$caches $s=$dir/latents_v2_$s.pt"; done
    python -m experiments.eval.fig_embed --name "$name" --caches $caches --figs $FIGS ${FIG_ARGS:-} || st=$?
    python -m experiments.eval.fig_embed --name "$name" --caches $caches --figs ${FIGS//neighbours/} --centre ${FIG_ARGS:-} || st=$?
done
echo "exit $st"
exit $st
