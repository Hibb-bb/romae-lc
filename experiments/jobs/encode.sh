#!/bin/bash
#SBATCH --job-name=encode
#SBATCH --account=p32593
#SBATCH --partition=gengpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110g
#SBATCH --time=02:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The window latents of one or more runs (experiments.eval.encode).
#   sbatch experiments/jobs/encode.sh RUN [RUN ...]
#   sbatch --export=ALL,SURVEYS=ATLAS,SPLITS="test" experiments/jobs/encode.sh enc_ln3k_union
# Settings (environment):
#   DATA     the data folder. Default: the checkpoint's own (encode.py reads it from the ckpt).
#            A checkpoint from the other machine stores a path that does not exist here: set this.
#   DEST     where the files go (default experiments/results/latents): DEST/<RUN><TAG>.pt and .json
#   SURVEYS  keep only these surveys' bands (ZTF, ATLAS, ASASSN; 'all' = every band).
#            Default: the checkpoint's. The name goes into TAG, so caches of different surveys
#            do not overwrite each other -- card_xsurvey needs them side by side.
#   SPLITS   which splits to encode (default "train validation"). card_xsurvey --score needs "test".
set -uo pipefail
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
# Quest keeps the PC_matches sets outside /projects/bfrf; experiments/data.py reads PC_MATCHES.
[ -d /projects/bfrf/data/PC_matches ] || export PC_MATCHES=${PC_MATCHES:-/projects/b1094/StarEmbed/data/PC_matches}
source "${VENV:-.venv}/bin/activate"
DEST=${DEST:-experiments/results/latents}
SPLITS=${SPLITS:-train validation}
mkdir -p "$DEST"
# The tag keeps one cache per (run, surveys, splits) so a later run does not clobber an earlier one.
TAG=""
[ -n "${SURVEYS:-}" ] && TAG="${TAG}_$(echo "$SURVEYS" | tr -d ' ')"
[ "$SPLITS" = "test" ] && TAG="${TAG}_test"   # a test-only cache; an all-splits one keeps the plain name
st=0
for r in "$@"; do
    ck="experiments/runs/$r/mae.pt"
    [ -f "$ck" ] || { echo "no checkpoint $ck"; st=2; continue; }
    out="$DEST/${r}${TAG}.pt"
    echo "=== $r -> $out  (surveys ${SURVEYS:-<ckpt>}, splits $SPLITS, data ${DATA:-<ckpt>}) ==="
    python -m experiments.eval.encode --ckpt "$ck" --out "$out" \
        ${DATA:+--data "$DATA"} ${SURVEYS:+--surveys $SURVEYS} \
        --splits $SPLITS --workers 8 --device cuda || st=$?
done
echo "exit $st"
exit $st
