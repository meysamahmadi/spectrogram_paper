#!/bin/bash
#SBATCH --job-name=perm_vb2022_psd
#SBATCH --account=miss
#SBATCH --partition=l40s_normal_q
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=15:00:00
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/projects/genfwiml/meysam/slurm_logs/perm_vb2022_psd_%j.out
#SBATCH --error=/projects/genfwiml/meysam/slurm_logs/perm_vb2022_psd_%j.err

set -euo pipefail

echo "============================================================"
echo "Job started on: $(date)"
echo "Job ID        : ${SLURM_JOB_ID}"
echo "Node          : $(hostname)"
echo "Submit dir    : ${SLURM_SUBMIT_DIR}"
echo "============================================================"

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
PY_SCRIPT="${SLURM_SUBMIT_DIR}/permutation_test_vb2022_preaug_psdnoise.py"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"
LOG_DIR="/projects/genfwiml/meysam/slurm_logs"

# Default checkpoint for the VB2022 preaug PSD/SNR model.
# Change this if your newest training run is somewhere else.
CHECKPOINT="/projects/genfwiml/meysam/final_runs/ai_21/best_model.pt"

RUN_TAG="vb2022_preaug_psdnoise_$(date +%Y%m%d_%H%M%S)"
OUT_DIR="/projects/genfwiml/meysam/permutation_tests/${RUN_TAG}"

mkdir -p "${LOG_DIR}"
mkdir -p "${OUT_DIR}"

[[ -f "${PY_SCRIPT}" ]] || {
    echo "Missing Python script: ${PY_SCRIPT}"
    echo "Put permutation_test_vb2022_preaug_psdnoise.py in the same folder where you run sbatch."
    exit 1
}

[[ -d "${TEST_DIR}" ]] || {
    echo "Missing TEST_DIR: ${TEST_DIR}"
    exit 1
}

[[ -f "${CHECKPOINT}" ]] || {
    echo "Missing CHECKPOINT: ${CHECKPOINT}"
    echo "Edit CHECKPOINT in this SLURM file to point to your best_model.pt."
    exit 1
}

# ------------------------------------------------------------
# Environment
# ------------------------------------------------------------
module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONWARNINGS="default"

cd "${SLURM_SUBMIT_DIR}"

echo "Python: $(which python)"
python --version

echo "CUDA check:"
python - <<'PY'
import torch
print("torch version:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY

nvidia-smi || true

echo "============================================================"
echo "Running permutation test"
echo "Script    : ${PY_SCRIPT}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Test dir  : ${TEST_DIR}"
echo "Output dir: ${OUT_DIR}"
echo "============================================================"

python -u "${PY_SCRIPT}" \
    --checkpoint "${CHECKPOINT}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUT_DIR}" \
    --batch_size 128 \
    --preprocess_batch_size 256 \
    --seed 7 \
    --repeats 5 \
    --expected_time 500 \
    --cosine_taper_ms 20 \
    --filter_low 20 \
    --filter_high 50 \
    --norm_x_excl_receivers 11 12 \
    --run_receiver_permutation \
    --run_time_window_permutation \
    --time_window_ms 50

# For a quick debug run, use this instead:
# python -u "${PY_SCRIPT}" \
#     --checkpoint "${CHECKPOINT}" \
#     --test_dir "${TEST_DIR}" \
#     --output_dir "${OUT_DIR}_debug" \
#     --batch_size 128 \
#     --preprocess_batch_size 256 \
#     --seed 7 \
#     --repeats 2 \
#     --max_samples 256 \
#     --run_receiver_permutation \
#     --run_time_window_permutation \
#     --time_window_ms 100

echo "============================================================"
echo "Job finished on: $(date)"
echo "Results saved in: ${OUT_DIR}"
echo "============================================================"
