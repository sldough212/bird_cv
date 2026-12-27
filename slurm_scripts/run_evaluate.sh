#!/bin/bash
# Evaluate: first argument is the mode (sweep, test, model), the rest go
# to evaluate.py, e.g.
#   sbatch slurm_scripts/run_evaluate.sh test --run-id ID [--dataset DATASET_ID]
#   sbatch --gres=gpu:1 --partition=mb-l40s,mb-a30,mb-h100,mb-a6000 --exclude=mba30-005,mbl40s-003 slurm_scripts/run_evaluate.sh model --role classifier --run-id TRAIN_RUN_ID [--dataset DATASET_ID]
#SBATCH --account=passerinagenome
#SBATCH --time=3-00:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4

echo "SLURM_JOB_ID:" $SLURM_JOB_ID
start=$(date +'%D %T')
echo "Start:" $start
module purge
module load gcc/14.2.0 python/3.12.0

cd $SLURM_SUBMIT_DIR

source .venv/bin/activate

export PYTHONUNBUFFERED=1

CONFIG=${CONFIG:-bird_cv/pipelines/configs/config.toml}
python3 bird_cv/pipelines/evaluate.py $CONFIG "$@"
status=$?
end=$(date +'%D %T')
echo "End:" $end
exit $status
