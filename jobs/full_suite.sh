#!/bin/bash
# Full experiment suite (configs/full_suite.yaml): main_24, compute_a, compute_b, small_1000,
# small_5000, one after another with parallel workers on one GPU.
#
# Once, from the repository root on a node with internet access:
#   python -m src.scripts.run_suite --config configs/full_suite.yaml --prepare
# Then, from the repository root:
#   sbatch jobs/full_suite.sh                        # everything
#   sbatch jobs/full_suite.sh --only main_24         # arguments go to run_suite
#
# 20 min before the time limit the suite checkpoints and exits with code 3; the job then
# resubmits itself and continues, until everything is finished. Cancel with scancel.
#SBATCH --partition=student
#SBATCH --account=20-stud-2627-z
#SBATCH --gres=gpu:1
#SBATCH --time=0-24:00:00
#SBATCH --job-name=el-full-suite
#SBATCH --output=logs/full_suite_%j.out
#SBATCH --cpus-per-task=13
#SBATCH --mem=48G
#SBATCH --signal=B:USR1@1200

cd "${SLURM_SUBMIT_DIR:?submit this script with sbatch}" || exit 1
source /mnt/evafs/groups/mi2lab/akingston/venvs/el-rp/bin/activate || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# One core for the coordinator, one per worker. Change both with e.g. --cpus-per-task=17.
WORKERS=$((${SLURM_CPUS_PER_TASK:-13} - 1))

# In the background, so that this shell can react to SIGUSR1 and forward it.
python -m src.scripts.run_suite --config configs/full_suite.yaml --workers "$WORKERS" "$@" &
PID=$!
SIGNALLED=0
trap 'SIGNALLED=1; kill -USR1 "$PID" 2>/dev/null' USR1

# The trap interrupts `wait`: wait again to get the real exit code.
wait "$PID"; STATUS=$?
while [[ $SIGNALLED -eq 1 ]]; do
    SIGNALLED=0
    wait "$PID"; STATUS=$?
done

if [[ $STATUS -eq 3 ]]; then
    echo "Stopped gracefully; resubmitting"
    # singleton: start only after this job has ended
    sbatch --dependency=singleton --cpus-per-task="${SLURM_CPUS_PER_TASK:-13}" \
        jobs/full_suite.sh "$@"
fi
exit "$STATUS"
