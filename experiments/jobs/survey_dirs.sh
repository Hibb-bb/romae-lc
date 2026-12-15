#!/bin/bash
#SBATCH --account=p32234
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --time=12:00:00
#SBATCH --job-name=survey_dirs
#SBATCH --output=experiments/logs/%x-%j.out
#SBATCH --error=experiments/logs/%x-%j.err
# The cheap check: take the directions that separate the surveys out of the states, then transfer.
#   sbatch experiments/jobs/survey_dirs.sh enc_ln4k enc_ln4ka enc_ln4k_union
#
# Latent caches only, but the star probe over ~40k stars needs the GPU: on CPU it is some two orders
# of magnitude slower, far past the 4 h of the short partition. Missing min2 caches are encoded first
# (experiments.eval.encode takes norm and every other data setting from the checkpoint's own args, so
# an asinh run is encoded as asinh).
#
# Each line is "fit:score:other"; "other" is the far end of the survey axis that is removed. The two
# within-survey lines are the CONTROLS: they remove the SAME ZTF/ASASSN offset as the transfer lines,
# so a collapse there would mean the removal destroys star information and not only the survey.
# projK is the failed-removal control and is the expensive variant (K logistic fits), so it runs on
# the headline cell only.
set -u
[ -d /projects/bfrf/data/PC_matches ] || export PC_MATCHES=${PC_MATCHES:-/projects/b1094/StarEmbed/data/PC_matches}
source "${VENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} PYTHONUNBUFFERED=1
DATA=${DATA:-${PC_MATCHES:-/projects/bfrf/data/PC_matches}/ZTF-ATLAS-ASASSN-min2}
st=0

for run in "$@"; do
    R=experiments/runs/$run
    ck=$R/mae.pt
    [ -f "$ck" ] || { echo "MISSING $ck -- skipping $run"; continue; }
    # ---- encode whatever min2 cache is missing
    for s in ZTF ASASSN ATLAS; do
        [ -f "$R/latents_min2_${s}.pt" ] || { echo "=== encode $run $s (train+validation) ==="
            python -m experiments.eval.encode --ckpt "$ck" --data "$DATA" --surveys "$s" \
                --out "$R/latents_min2_${s}.pt" || st=$?; }
        [ -f "$R/latents_min2_${s}_test.pt" ] || { echo "=== encode $run $s (test) ==="
            python -m experiments.eval.encode --ckpt "$ck" --data "$DATA" --surveys "$s" --splits test \
                --out "$R/latents_min2_${s}_test.pt" || st=$?; }
    done
    # ---- the check: fit:score:axis-other, and which variants that cell runs
    for triple in ${PAIRS:-ZTF:ASASSN:ASASSN:all ZTF:ATLAS:ATLAS:noproj ZTF:ZTF:ASASSN:noproj ASASSN:ASASSN:ZTF:noproj}; do
        IFS=: read -r f s o which <<< "$triple"
        out=experiments/results/survey_dirs/${run}_${f}_to_${s}.json
        [ -f "$out" ] && { echo "have $out"; continue; }
        miss=
        for c in "$R/latents_min2_${f}.pt" "$R/latents_min2_${s}_test.pt" "$R/latents_min2_${s}.pt" "$R/latents_min2_${o}.pt"; do
            [ -f "$c" ] || miss="$miss $c"
        done
        [ -n "$miss" ] && { echo "MISSING$miss -- skipping $run $f->$s"; continue; }
        vars="raw center zscore meandiff"
        [ "$which" = "all" ] && vars="$vars proj16"
        echo "=== $run: fit $f, score $s, survey axis $f vs $o, variants: $vars ==="
        python -u -m experiments.tools.survey_dirs \
            --fit "$R/latents_min2_${f}.pt" \
            --score "$R/latents_min2_${s}_test.pt" \
            --target-fit "$R/latents_min2_${s}.pt" \
            --dir-b "$R/latents_min2_${o}.pt" \
            --variants $vars --ks ${KS:-16} --proj-cap ${PROJ_CAP:-50000} \
            --epochs ${EPOCHS:-40} --tasks ${TASKS:-class} \
            --confusion ${CONFUSION:-raw meandiff} \
            --out "$out" || st=$?
    done
done
echo "survey_dirs exit $st"
exit $st
