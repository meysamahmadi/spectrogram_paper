#!/bin/bash
#SBATCH -J vb2025_pre_perm
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --account=miss
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail

mkdir -p logs

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONWARNINGS="default"

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

# ============================================================
# VB2025 proposed preaug loaded-model permutation analysis
#
# This loads a trained model from a previous run:
#   train_vantassel_paper24_preaug.py
#
# It does NOT retrain. It only evaluates:
#   baseline
#   time-branch permutation
#   FFT-branch permutation
#   both-branch permutation
# ============================================================

PY_SCRIPT="run_vb2025_preaug_loaded_model_permutation.py"

TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

# Automatically use the most recent VB2025 proposed preaug run.
# If you want a specific run, replace this with the exact run path.
RUN_DIR="$(ls -dt /projects/genfwiml/fwi_training_runs/vb2025_proposed_preaug_paper24_* | head -n 1)"

BATCH_SIZE=32
NUM_WORKERS=8
PERM_REPEATS=5

echo "============================================================"
echo "VB2025 proposed preaug loaded-model permutation analysis"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : $PWD"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version
echo "============================================================"

echo "Checking packages and GPU"
python - <<'PY'
import h5py, numpy, scipy, torch, matplotlib
print("packages OK")
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

nvidia-smi || true

echo "============================================================"
echo "Permutation settings"
echo "Script       : ${PY_SCRIPT}"
echo "Run dir      : ${RUN_DIR}"
echo "Test dir     : ${TEST_DIR}"
echo "Batch size   : ${BATCH_SIZE}"
echo "Workers      : ${NUM_WORKERS}"
echo "Repeats      : ${PERM_REPEATS}"
echo "============================================================"

test -f "${PY_SCRIPT}"
test -d "${RUN_DIR}"
test -d "${TEST_DIR}"
test -f "${RUN_DIR}/best_model.pt"

python -u "${PY_SCRIPT}" \
    --run_dir "${RUN_DIR}" \
    --test_dir "${TEST_DIR}" \
    --batch_size "${BATCH_SIZE}" \
    --num_workers "${NUM_WORKERS}" \
    --perm_repeats "${PERM_REPEATS}" \
    --dc_correction \
    --cosine_taper_ms 20 \
    --filter_low 20 \
    --filter_high 50 \
    --norm_x_excl_receivers 11 12 \
    --perm_modes time fft both

echo "============================================================"
echo "Permutation analysis complete"
echo "End time: $(date)"
echo "Results saved under:"
echo "${RUN_DIR}/permutation_analysis_preaug_loaded_model"
echo "============================================================"
