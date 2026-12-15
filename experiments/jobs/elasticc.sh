#!/bin/bash
#SBATCH --job-name=elasticc
#SBATCH --account=p32593
#SBATCH --partition=gengpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=02:00:00
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The few-label test on the variable stars of ELAsTiCC (simulated LSST: a survey the encoder never saw).
# For each run: the frozen encoder on the ELAsTiCC stars (experiments.eval.elasticc_feats), once with all six
# LSST bands and once with g and r only, then experiments.eval.few_label on the six variable-star classes and
# on the four periodic ones. Submit from the repo root.
#   sbatch experiments/jobs/elasticc.sh RUN [RUN ...]
# RUN is a run name under experiments/runs, or the path of a checkpoint (.../NAME/mae.pt).
# -> experiments/results/elasticc/RUN_{ugrizY,gr}/  (features, info.json, few_all/, few_periodic/)
#
# The data: a folder with train.parquet and test.parquet (the cleaned ELAsTiCC tables), by default
# /projects/bfrf/ELAsTiCC. On another machine:  ELASTICC_DATA_ROOT=/path/to/ELAsTiCC sbatch ... elasticc.sh RUN
# The #SBATCH lines above are for the GH200 cluster; on another cluster change the account and partition.
#
# Settings (environment):
#   ELASTICC_DATA_ROOT  the data folder (see above)
#   PER_CLASS   stars per class, train and test (default "2000 2000")
#   FEATS_ARGS  extra flags for elasticc_feats;  FEW_ARGS  extra flags for few_label
#   VENV        the python environment
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
# A machine without /projects/bfrf (Quest) keeps the ELAsTiCC parquet files elsewhere; the default
# root of experiments/eval/elasticc_feats.py is the Delta one. Set ELASTICC_ROOT yourself to override.
[ -d /projects/bfrf/ELAsTiCC ] || ELASTICC_ROOT=${ELASTICC_ROOT:-/projects/b1094/StarEmbed/data/ELAsTiCC}
ROOT_ARG=${ELASTICC_ROOT:+--root "$ELASTICC_ROOT"}
MAP=$(mktemp)
echo '{"EB": "EB", "RRL": "RRL", "Cepheid": "Cepheid", "d-Sct": "d-Sct"}' > "$MAP"
st=0
for r in "$@"; do
    case "$r" in
        *.pt) ck=$r ;;
        *) ck=experiments/runs/$r/mae.pt ;;
    esac
    name=$(basename "$(dirname "$ck")")
    for bands in "u g r i z Y" "g r"; do
        out=experiments/results/elasticc/${name}_$(echo $bands | tr -d ' ')
        echo "===== $name, bands $bands"
        [ -f "$out/info.json" ] || python -m experiments.eval.elasticc_feats --ckpt "$ck" --out "$out" --bands $bands \
            --max-per-class ${PER_CLASS:-2000 2000} $ROOT_ARG ${FEATS_ARGS:-} || st=$?
        CUDA_VISIBLE_DEVICES= python -m experiments.eval.few_label --sets mean="$out/mean" hand="$out/hand" --out "$out/few_all" ${FEW_ARGS:-} || st=$?
        CUDA_VISIBLE_DEVICES= python -m experiments.eval.few_label --sets mean="$out/mean" hand="$out/hand" --out "$out/few_periodic" --class-map "$MAP" ${FEW_ARGS:-} || st=$?
    done
done
rm -f "$MAP"
echo "exit $st"
exit $st
