#!/bin/bash
#SBATCH --job-name=scaling-check
#SBATCH --account=bfrf-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=01:30:00
#SBATCH --output=period/logs/%x-%j.out
#SBATCH --error=period/logs/%x-%j.err
# What the input scaling does to the data, without a model (period.scaling_check): Lomb-Scargle on the
# scaled values, the same star in two surveys, the noise share and the tails. CPU only.
#   sbatch period/jobs/scaling_check.sh        ARGS: extra flags for period.scaling_check
export OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1
st=0
period/.venv/bin/python -m period.scaling_check ${ARGS:-} || st=$?
echo "exit $st"
exit $st
