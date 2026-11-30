#!/bin/bash
#SBATCH --account=passerinagenome
#SBATCH --time=1-00:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --job-name=run_experiments
#SBATCH --output=run_experiments-%j.out
# Launch every experiment config, staggered so no two jobs build the same
# dataset directory at once. From the repo root:
#   export LABEL_STUDIO_API_KEY=...
#   RUN_SUFFIX=_v2 sbatch slurm_scripts/run_experiments.sh
# Each RUN_ID is the config name plus RUN_SUFFIX (default none), so a rerun
# gets fresh ids instead of colliding with the last one.
#
# 1. groups_yolo_videomae: fresh Label Studio export, builds yolo/ + videomae/
# 2. its prepare done   -> identity_yolo_videomae, pinned to that export
# 3. its build done     -> the other groups runs on its dataset
# 4. groups_yolo_vjepa2's build done -> groups_rfdetr_vjepa2 and
#    groups_rfdetr_recall_vjepa2 (share videomae_256/)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
: "${LABEL_STUDIO_API_KEY:?export LABEL_STUDIO_API_KEY first}"

E=bird_cv/pipelines/configs/experiments
B=/gscratch/pdoughe1/full_pipeline/pipeline_run
SUFFIX=${RUN_SUFFIX:-}
FIRST=groups_yolo_videomae
ALL=(groups_yolo_videomae identity_yolo_videomae groups_rfdetr_videomae
    groups_videomae_cage groups_vjepa2_cage groups_yolo_vjepa2 groups_rfdetr_vjepa2
    groups_rfdetr_recall_vjepa2)

log() { echo "[$(date '+%F %T')] $*"; }

# Refuse to reuse a RUN_ID: prepare would return the old dataset untouched
for name in "${ALL[@]}"; do
    id=$name$SUFFIX
    if [ -e "$B/datasets/$id" ] || compgen -G "$B/models/*/$id" >/dev/null; then
        log "RUN_ID $id already exists under $B; set another RUN_SUFFIX"
        exit 1
    fi
done

# submit NAME [ARGS...]: launch one experiment; its submit.sh output is in OUT
submit() {
    local name=$1
    shift
    log "submitting $name$SUFFIX $*"
    OUT=$(CONFIG=$E/$name.toml RUN_ID=$name$SUFFIX bash slurm_scripts/submit.sh "$@")
    echo "$OUT"
}

# job STAGE: that stage's job id from the last submit's output
job() { echo "$OUT" | sed -n "s/^$1=\([0-9]*\).*/\1/p"; }

# wait_for NAME ID: block until the job completes; exit if it fails
wait_for() {
    log "waiting for $1 (job $2)"
    while true; do
        state=$(sacct -j "$2" -X -n -o State | head -n1 | tr -d ' ')
        case "$state" in
            COMPLETED) log "$1 completed"; return ;;
            "" | PENDING | RUNNING | REQUEUED | CONFIGURING | COMPLETING) sleep 120 ;;
            *) log "$1 (job $2) ended $state; stopping. Logs: $B/slurm_logs/"; exit 1 ;;
        esac
    done
}

submit $FIRST
prepare=$(job prepare)
build=$(job build_datasets)

wait_for "$FIRST prepare" "$prepare"
SNAP=$B/datasets/$FIRST$SUFFIX/annotations
submit identity_yolo_videomae \
    --detect-export "$SNAP/detect.json" --classify-export "$SNAP/classify.json"

wait_for "$FIRST build_datasets" "$build"
for name in groups_rfdetr_videomae groups_videomae_cage groups_vjepa2_cage; do
    submit $name --dataset $FIRST$SUFFIX
done
submit groups_yolo_vjepa2 --dataset $FIRST$SUFFIX
vjepa_build=$(job build_datasets)

wait_for "groups_yolo_vjepa2 build_datasets" "$vjepa_build"
for name in groups_rfdetr_vjepa2 groups_rfdetr_recall_vjepa2; do
    submit $name --dataset $FIRST$SUFFIX
done

log "all experiments submitted; results in $B/eval/<config>$SUFFIX/test/"
