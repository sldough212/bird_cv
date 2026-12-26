#!/bin/bash
# Quick check of the speedup_* experiments: each on the same two 1-minute val
# videos, one after another on one GPU so their timings compare. Outputs go to
# infer/quick_<experiment>. Timings and a rough look only, not a macro-F1 result.
#   sbatch slurm_scripts/run_speedup_quick.sh
# mbl40s-003 is excluded because CUDA failed to start there (December 2026).
#SBATCH --account=passerinagenome
#SBATCH --job-name=speedup_quick
#SBATCH --time=2:00:00
#SBATCH --partition=mb-a6000,mb-l40s,mb-a30
#SBATCH --exclude=mbl40s-003
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

module purge
module load gcc/14.2.0 python/3.12.0

cd $SLURM_SUBMIT_DIR

source .venv/bin/activate

export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD

# Log the GPU, and stop here if CUDA is broken rather than once per experiment
python3 -c 'import torch; print(torch.cuda.get_device_name())' || exit 1

status=0
for name in rfdetr_base rfdetr_fp16 rfdetr_fast cage_base cage_fp16 cage_fast; do
    weights=()
    [[ $name == cage_* ]] && weights=(--train-run-id groups_vjepa2_cage_v2)
    echo "=== $name $(date +%T)"
    python3 bird_cv/pipelines/infer.py \
        "bird_cv/pipelines/configs/experiments/speedup_$name.toml" \
        --run-id "quick_$name" --camera I40,I28,L22,H7 --limit 2 "${weights[@]}" || status=1
done
echo "=== done $(date +%T)"
exit $status
