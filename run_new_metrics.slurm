#!/bin/bash
#SBATCH --job-name=new_metrics
#SBATCH --account=miss
#SBATCH --partition=l40s_normal_q
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/projects/genfwiml/meysam/slurm_logs/new_metrics_%j.out
#SBATCH --error=/projects/genfwiml/meysam/slurm_logs/new_metrics_%j.err

set -euo pipefail

echo "============================================================"
echo "Job started on: $(date)"
echo "Job ID        : ${SLURM_JOB_ID}"
echo "Job name      : ${SLURM_JOB_NAME}"
echo "Node          : $(hostname)"
echo "Submit dir    : ${SLURM_SUBMIT_DIR}"
echo "============================================================"

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
PY_SCRIPT="${SLURM_SUBMIT_DIR}/new_metrics.py"
LOG_DIR="/projects/genfwiml/meysam/slurm_logs"
OUT_DIR="/projects/genfwiml/meysam/test_data_image_similarity_metrics_corrected"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

mkdir -p "${LOG_DIR}"
mkdir -p "${OUT_DIR}"

[[ -f "${PY_SCRIPT}" ]] || {
    echo "Missing Python script: ${PY_SCRIPT}"
    echo "Make sure new_metrics.py is in the same folder where you run sbatch."
    exit 1
}

[[ -d "${TEST_DIR}" ]] || {
    echo "Missing test directory: ${TEST_DIR}"
    exit 1
}

# ------------------------------------------------------------
# Environment
# ------------------------------------------------------------
module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

export PYTHONUNBUFFERED=1
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

cd "${SLURM_SUBMIT_DIR}"

echo "Python:"
which python
python --version

echo "Package/GPU check:"
python - <<'PY'
import h5py, numpy, scipy, pandas, torch
print("packages OK")
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY

echo "nvidia-smi:"
nvidia-smi || true

echo "============================================================"
echo "Running corrected new_metrics.py"
echo "============================================================"

python -u "${PY_SCRIPT}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUT_DIR}" \
    --batch_size 64 \
    --models ai_14 ai_1 ai_16 ai_21 ai_20 ai_19 \
    --print_every_batches 10

# For a fast debugging run, use this instead of the command above:
# python -u "${PY_SCRIPT}" \
#     --test_dir "${TEST_DIR}" \
#     --output_dir "${OUT_DIR}_debug" \
#     --batch_size 32 \
#     --max_test_samples 256 \
#     --models ai_16 ai_19 \
#     --print_every_batches 1

# To skip robustness MAPD and only compute clean accuracy metrics, add:
#     --no_robustness

echo "============================================================"
echo "Job finished on: $(date)"
echo "Output directory: ${OUT_DIR}"
echo "============================================================"
