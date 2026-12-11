#!/bin/bash
# Run a command on a GPU that one of my running jobs already holds (for example an
# OnDemand Jupyter session with a GPU), instead of waiting in the queue for a new job:
#     jobs/run_on_gpu.sh python -I scripts/03_embed_ecgfm.py --split val
# If none of my jobs holds a GPU it stops, unless --submit is given, which queues the
# batch script instead:
#     jobs/run_on_gpu.sh --submit jobs/embed_ecgfm.qsub SPLIT=val
REPO=$(cd "$(dirname "$0")/.." && pwd)
ENVP=${FAIRSEQ_ENV:-/projectnb/ec500wc/projects/project_team_10/$USER/envs/fairseq}

SUBMIT=0
if [ "$1" = "--submit" ]; then SUBMIT=1; shift; fi

# Look through my running jobs for one that was granted a GPU and note its host.
host=""
for id in $(qstat -u "$USER" -s r | awk '$1 ~ /^[0-9]+$/ {print $1}'); do
    if qstat -j "$id" | grep -q 'gpus='; then
        host=$(qstat -u "$USER" -s r | awk -v i="$id" '$1==i {print $8}' | sed 's/.*@//; s/[.].*//')
        [ -n "$host" ] && break
    fi
done

if [ -z "$host" ]; then
    if [ "$SUBMIT" = 1 ]; then
        f=$1; shift
        if [ -n "$1" ]; then exec qsub -v "$1" "$f"; fi
        exec qsub "$f"
    fi
    echo "No running GPU job of yours. Start one in OnDemand (Jupyter, 1 GPU), or add --submit." >&2
    exit 1
fi

echo "[gpu] running on $host" >&2
printf -v cmd '%q ' "$@"      # quote the command safely for the remote shell
# SSH to that node, pick up the job's GPU (gpu_attach.sh), activate the env and run.
exec ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "$host" \
    "source '$REPO/jobs/gpu_attach.sh'; module load miniconda; conda activate '$ENVP'; cd '$REPO'; $cmd"
