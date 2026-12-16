#!/bin/bash
# One long run on the fast partition (ghx4-interactive: 2 hours a job, one job per user), as a chain of links.
# Run it on the login node, from the repo root, in the background:
#   nohup bash experiments/jobs/chain_interactive.sh NAME RECIPE [extra args of experiments.train] > experiments/logs/chain-NAME.log 2>&1 &
# NAME is the run (folder experiments/runs/NAME, also the job name). Each link is experiments/jobs/train.sh
# with a training budget of BUDGET seconds (default 5700) in a job of 2 hours; the next link is submitted when
# the last one has left the queue, and resumes from last.pt. It stops when the run is done (DONE exists), when
# a link fails, or after MAX_LINKS links (default 8). No test card (EVAL=0): score the run afterwards.
# WAIT_JOB: a job id to wait for first. WAIT_OK: a line that must be in WAIT_LOG, or the chain does not start
# (for the 60-step check before a long run).
set -uo pipefail
NAME=${1:?run name}; RECIPE=${2:?recipe name}; shift 2
OUT=experiments/runs/$NAME
gone() { until [ -z "$(squeue -h -j "$1" 2>/dev/null)" ]; do sleep 60; done; }
if [ -n "${WAIT_JOB:-}" ]; then
    gone "$WAIT_JOB"
    if [ -n "${WAIT_OK:-}" ] && ! grep -q "$WAIT_OK" "${WAIT_LOG:?}"; then
        echo "the check did not pass (no '$WAIT_OK' in $WAIT_LOG): the chain does not start"; exit 1
    fi
fi
for link in $(seq "${MAX_LINKS:-8}"); do
    [ -f "$OUT/DONE" ] && break
    out=$(sbatch --partition=ghx4-interactive --time=02:00:00 --job-name="$NAME" \
        --export=ALL,OUT="$OUT",BUDGET="${BUDGET:-5700}",EVAL=0,MAX_LINKS=1 experiments/jobs/train.sh "$RECIPE" "$@" 2>&1)
    echo "$(date '+%F %T') link $link: $out"
    jid=$(echo "$out" | awk '/Submitted batch job/ {print $NF}')
    [ -n "$jid" ] || { echo "could not submit: stop"; exit 1; }
    gone "$jid"
    state=$(sacct -j "$jid" -X -n -o State | tr -d ' ')
    echo "$(date '+%F %T') link $link (job $jid) ended: $state"
    grep -h "target std" "experiments/logs/$NAME-$jid.out" 2>/dev/null | tail -1 | cut -c1-200
    [ "$state" = COMPLETED ] || { echo "the link did not complete: stop"; exit 1; }
done
[ -f "$OUT/DONE" ] && echo "done: $(cat "$OUT/DONE")" || echo "not done after ${MAX_LINKS:-8} links"
