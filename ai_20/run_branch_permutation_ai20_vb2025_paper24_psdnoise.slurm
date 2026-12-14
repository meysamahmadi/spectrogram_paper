#!/bin/bash
#SBATCH -J perm_ai20
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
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
# PATHS
# ============================================================

WORK_DIR="/projects/genfwiml/meysam/ai_20"

RUN_DIR="/projects/genfwiml/meysam/final_runs/ai_20"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

PY_SCRIPT="${WORK_DIR}/branch_permutation_ai20_vb2025_paper24_psdnoise.py"
OUTPUT_DIR="${RUN_DIR}/branch_permutation_test"

# Find checkpoint in ai_20 folder.
if [[ -f "${RUN_DIR}/best_model.pt" ]]; then
    CHECKPOINT="${RUN_DIR}/best_model.pt"
elif [[ -f "${RUN_DIR}/best_model.pth" ]]; then
    CHECKPOINT="${RUN_DIR}/best_model.pth"
elif [[ -f "${RUN_DIR}/model_best.pt" ]]; then
    CHECKPOINT="${RUN_DIR}/model_best.pt"
elif [[ -f "${RUN_DIR}/checkpoint_best.pt" ]]; then
    CHECKPOINT="${RUN_DIR}/checkpoint_best.pt"
elif [[ -f "${RUN_DIR}/last_model.pt" ]]; then
    CHECKPOINT="${RUN_DIR}/last_model.pt"
elif [[ -f "${RUN_DIR}/last_model.pth" ]]; then
    CHECKPOINT="${RUN_DIR}/last_model.pth"
else
    echo "ERROR: Could not find checkpoint in ${RUN_DIR}"
    echo "Checked: best_model.pt, best_model.pth, model_best.pt, checkpoint_best.pt, last_model.pt, last_model.pth"
    exit 1
fi

echo "============================================================"
echo "AI-20: VB2025 Paper24 preaug + PSD/SNR colored-noise training"
echo "Branch permutation test using saved trained model"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : ${WORK_DIR}"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version
echo "Analysis code: ${PY_SCRIPT}"
echo "Run dir      : ${RUN_DIR}"
echo "Checkpoint   : ${CHECKPOINT}"
echo "Test dir     : ${TEST_DIR}"
echo "Output dir   : ${OUTPUT_DIR}"
echo "============================================================"

python - <<'PY'
import h5py, numpy, scipy, torch, matplotlib
print("packages OK")
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

nvidia-smi || true

[[ -f "${PY_SCRIPT}" ]] || { echo "Missing PY_SCRIPT: ${PY_SCRIPT}"; exit 1; }
[[ -d "${RUN_DIR}" ]] || { echo "Missing RUN_DIR: ${RUN_DIR}"; exit 1; }
[[ -f "${CHECKPOINT}" ]] || { echo "Missing CHECKPOINT: ${CHECKPOINT}"; exit 1; }
[[ -d "${TEST_DIR}" ]] || { echo "Missing TEST_DIR: ${TEST_DIR}"; exit 1; }

cd "${WORK_DIR}"

python -u "${PY_SCRIPT}" \
    --run_dir "${RUN_DIR}" \
    --checkpoint "${CHECKPOINT}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --expected_time 500 \
    --batch_size 64 \
    --num_workers 8 \
    --prefetch_factor 2 \
    --print_every 20 \
    --seed 7 \
    --perm_repeats 5 \
    --perm_modes time fft both \
    --dc_correction \
    --cosine_taper_ms 20 \
    --filter_low 20 \
    --filter_high 50 \
    --norm_x_excl_receivers 11 12

echo "============================================================"
echo "AI-20 branch permutation test complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
