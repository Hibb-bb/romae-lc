#!/bin/bash
#SBATCH --job-name=smoke
#SBATCH --account=p32593
#SBATCH --partition=gengpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110g
#SBATCH --time=00:40:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# A short GPU check of recipes before their long runs: STEPS training steps each (default 60), no wandb,
# no evaluation at the start. It shows that a step runs, how long it takes and how much memory it needs.
#   sbatch experiments/jobs/smoke.sh enc_ln3 enc_ln2b "enc_ln2d --extra-data /path"
# An argument is a recipe name, with extra flags after it when quoted. The runs go to $SCRATCH (default
# /work/hdd/bfrf/hibb/scratch/smoke) and can be thrown away.
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
# A machine without /projects/bfrf (Quest) keeps the PC_matches sets elsewhere; experiments/data.py
# reads PC_MATCHES. Set it yourself to override.
[ -d /projects/bfrf/data/PC_matches ] || export PC_MATCHES=${PC_MATCHES:-/projects/b1094/StarEmbed/data/PC_matches}
source .venv/bin/activate
# Quest has no /work/hdd: the throwaway runs go beside the checkout instead.
[ -d /work/hdd/bfrf ] || SCRATCH=${SCRATCH:-/projects/b1094/ywl7940/scratch/smoke}
SCRATCH=${SCRATCH:-/work/hdd/bfrf/hibb/scratch/smoke}
mkdir -p "$SCRATCH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bad=0
for item in "$@"; do
    set -- $item
    r=$1; shift
    echo "=================== $r $*"
    python -m experiments.train --recipe "experiments/recipes/$r.toml" --out "$SCRATCH/$r" --no-resume --no-eval-at-start \
        --workers 8 --pin-memory --steps "${STEPS:-60}" --log-every 10 --eval-every 100000 --ckpt-every 100000 "$@" 2>&1 \
        | grep -E "step +[0-9]+ |weighted|ladder|Error|error|Traceback|nan|skipp|windows|draws|extra|done" | tail -25
    st=${PIPESTATUS[0]}
    echo "exit $st: $r"; [ $st -eq 0 ] || bad=1
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
done
echo "smoke exit $bad"
exit $bad
