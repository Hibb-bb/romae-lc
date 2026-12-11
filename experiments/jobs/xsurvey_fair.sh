#!/bin/bash
#SBATCH --job-name=xsurvey-fair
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
# The fair cross-survey table of one or more runs (experiments.eval.retrieval_pairs): is a gap between two
# surveys due to the survey or to the wavelength? Submit from the repo root.
#   sbatch experiments/jobs/xsurvey_fair.sh RUN [RUN ...]
# For each run it encodes the test stars of the ZTF-ATLAS-ASASSN-min2 data once per band (and per half),
# next to the checkpoint (a cache that exists is not made again), then prints the table:
#   ceiling_ZTF_g      ZTF g odd points      against ZTF g even points      same band, same survey
#   ceiling_ASASSN_g   ASAS-SN g odd points  against ASAS-SN g even points  same band, same survey
#   wavelength         ZTF g                 against ZTF r                  other band, same survey
#   survey             ZTF g                 against ASAS-SN g              same band, other survey
#   survey_red         ZTF r                 against ATLAS o                close bands, other survey
#   both               ZTF g                 against ATLAS o                other band, other survey
# Settings (environment): DATA (default the v1 min2 folder), SPLIT (default test), MAX_ROWS (a quick run;
# the files then get the tag _rowsN), VENV.
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
[ -d .venv ] || VENV=${VENV:-/projects/bfrf/hibb/romae-lc/.venv}
source "${VENV:-.venv}/bin/activate"
DATA=${DATA:-/projects/bfrf/data/PC_matches/ZTF-ATLAS-ASASSN-min2}
SPLIT=${SPLIT:-test}
ROWS=""; TAG=""
if [ -n "${MAX_ROWS:-}" ]; then ROWS="--max-rows $MAX_ROWS"; TAG="_rows$MAX_ROWS"; fi
if [ $# -eq 0 ]; then echo "usage: sbatch experiments/jobs/xsurvey_fair.sh RUN [RUN ...]"; exit 2; fi
st=0
for r in "$@"; do
    case "$r" in *.pt) ck=$r ;; *) ck=experiments/runs/$r/mae.pt ;; esac
    dir=$(dirname "$ck"); name=$(basename "$dir")
    c() { echo "$dir/latents_band_${1}${2:+_$2}${TAG}_${SPLIT}.pt"; }   # c BAND [HALF]
    enc() {  # enc BAND [HALF]
        local out; out=$(c "$1" "${2:-}")
        [ -f "$out" ] || python -m experiments.eval.encode --ckpt "$ck" --data "$DATA" --surveys all --bands "$1" ${2:+--half $2} \
            $ROWS --splits "$SPLIT" --out "$out" || st=$?
    }
    enc g_ZTF; enc r_ZTF; enc g_ASASSN; enc o_ATLAS
    enc g_ZTF odd; enc g_ZTF even; enc g_ASASSN odd; enc g_ASASSN even
    python -m experiments.eval.retrieval_pairs --name "${name}${TAG}" --split "$SPLIT" \
        --pair ceiling_ZTF_g "$(c g_ZTF odd)" "$(c g_ZTF even)" \
        --pair ceiling_ASASSN_g "$(c g_ASASSN odd)" "$(c g_ASASSN even)" \
        --pair wavelength "$(c g_ZTF)" "$(c r_ZTF)" \
        --pair survey "$(c g_ZTF)" "$(c g_ASASSN)" \
        --pair survey_red "$(c r_ZTF)" "$(c o_ATLAS)" \
        --pair both "$(c g_ZTF)" "$(c o_ATLAS)" || st=$?
done
echo "exit $st"
exit $st
