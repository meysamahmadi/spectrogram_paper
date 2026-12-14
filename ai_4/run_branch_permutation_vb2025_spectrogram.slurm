#!/bin/bash
#SBATCH -J perm_vb2025_spec
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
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

# Existing trained run. This job does NOT train again.
RUN_DIR="/projects/genfwiml/fwi_training_runs/vb2025_preaug_spectrogram_20260615_194106"
CHECKPOINT="${RUN_DIR}/best_model.pt"

# Your existing training/model-definition script.
TRAIN_SCRIPT="/projects/genfwiml/meysam/ai_4/train_vantassel_paper24_preaug_spectrogram_fixed.py"

# New permutation-only script.
PERM_SCRIPT="branch_permutation_test_spectrogram.py"

TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"
OUTPUT_DIR="${RUN_DIR}/branch_permutation_$(date +%Y%m%d_%H%M%S)"

mkdir -p "${OUTPUT_DIR}"

echo "============================================================"
echo "VB2025 + spectrogram branch permutation test"
echo "This job loads a previous checkpoint and does NOT retrain."
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : $PWD"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version

echo "Checking packages and GPU"
python - <<'PY'
import h5py, numpy, scipy, torch, matplotlib
print('packages OK')
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
PY
nvidia-smi || true

echo "Run dir      : ${RUN_DIR}"
echo "Checkpoint   : ${CHECKPOINT}"
echo "Train script : ${TRAIN_SCRIPT}"
echo "Perm script  : ${PERM_SCRIPT}"
echo "Test dir     : ${TEST_DIR}"
echo "Output dir   : ${OUTPUT_DIR}"
echo "============================================================"

test -d "${RUN_DIR}"
test -f "${CHECKPOINT}"
test -f "${TRAIN_SCRIPT}"
test -f "${PERM_SCRIPT}"
test -d "${TEST_DIR}"

python -u "${PERM_SCRIPT}" \
    --run_dir "${RUN_DIR}" \
    --train_script "${TRAIN_SCRIPT}" \
    --checkpoint "${CHECKPOINT}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --batch_size 32 \
    --num_workers 8 \
    --prefetch_factor 2 \
    --num_repeats 3 \
    --branches time fft spectrogram \
    --seed 7

echo "============================================================"
echo "Branch permutation test complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
