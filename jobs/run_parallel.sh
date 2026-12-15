#!/bin/bash
# Parallel run of one experiment config: N worker processes share the GPU, each with one torch
# CPU thread (the setting of the original run; results depend on the thread count).
#
#   sbatch jobs/run_parallel.sh configs/main_24.yaml [workers] [stages]
#   sbatch jobs/run_parallel.sh configs/compute_a.yaml 12
#
# The run stops gracefully ~20 min before the time limit (SIGUSR1) and exits with code 3; the
# job then resubmits itself and the next job resumes where this one stopped. Before the first
# job of results/main: `python -m src.scripts.split_optuna_db --run results/main` and the
# `--stages data` download on a node with internet access (see configs/main_24.yaml).
#SBATCH --partition=student
#SBATCH --account=20-stud-2627-z
#SBATCH --gres=gpu:1
#SBATCH --time=0-24:00:00
#SBATCH --job-name=el-parallel
#SBATCH --output=logs/parallel_%j.out
#SBATCH --cpus-per-task=13
#SBATCH --mem=48G
#SBATCH --signal=B:USR1@1200

CONFIG=${1:?usage: sbatch jobs/run_parallel.sh <config> [workers] [stages]}
WORKERS=${2:-12}
STAGES=${3:-hpo,refit,extra}

source /mnt/evafs/groups/mi2lab/akingston/venvs/el-rp/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# Optional: CUDA MPS lets the workers' kernels run concurrently instead of time-slicing.
if [[ "${USE_MPS:-0}" == 1 ]]; then
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID
    export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d
    trap 'echo quit | nvidia-cuda-mps-control' EXIT
fi

# Run in the background so that the batch shell receives SIGUSR1 and can forward it.
python -m src.scripts.train_orchestrator --config "$CONFIG" --stages "$STAGES" \
    --workers "$WORKERS" -v --heartbeat-minutes 10 &
PID=$!
trap 'kill -USR1 $PID' USR1
wait $PID
STATUS=$?
# `wait` returns early (status > 128) when the trap fires: wait for the real exit.
while kill -0 $PID 2>/dev/null; do wait $PID; STATUS=$?; done

if [[ $STATUS -eq 3 ]]; then
    echo "stopped gracefully; resubmitting"
    sbatch "$0" "$CONFIG" "$WORKERS" "$STAGES"
fi
exit $STATUS
