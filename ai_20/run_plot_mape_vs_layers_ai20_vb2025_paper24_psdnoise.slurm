#!/bin/bash
#SBATCH -J mape_layers_ai20
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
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

JOB_DIR="/projects/genfwiml/meysam/final_runs/ai_20"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

PY_SCRIPT="${WORK_DIR}/plot_mape_vs_layers_ai20_vb2025_paper24_psdnoise.py"
OUTPUT_DIR="${JOB_DIR}/mape_vs_layers_test"

# Find checkpoint in ai_20 folder.
if [[ -f "${JOB_DIR}/best_model.pt" ]]; then
    CHECKPOINT="${JOB_DIR}/best_model.pt"
elif [[ -f "${JOB_DIR}/best_model.pth" ]]; then
    CHECKPOINT="${JOB_DIR}/best_model.pth"
elif [[ -f "${JOB_DIR}/model_best.pt" ]]; then
    CHECKPOINT="${JOB_DIR}/model_best.pt"
elif [[ -f "${JOB_DIR}/checkpoint_best.pt" ]]; then
    CHECKPOINT="${JOB_DIR}/checkpoint_best.pt"
elif [[ -f "${JOB_DIR}/last_model.pt" ]]; then
    CHECKPOINT="${JOB_DIR}/last_model.pt"
elif [[ -f "${JOB_DIR}/last_model.pth" ]]; then
    CHECKPOINT="${JOB_DIR}/last_model.pth"
else
    echo "ERROR: Could not find checkpoint in ${JOB_DIR}"
    echo "Checked:"
    echo "  best_model.pt"
    echo "  best_model.pth"
    echo "  model_best.pt"
    echo "  checkpoint_best.pt"
    echo "  last_model.pt"
    echo "  last_model.pth"
    exit 1
fi

echo "============================================================"
echo "AI-20: VB2025 Paper24 preaug + PSD/SNR colored-noise training"
echo "MAPE versus number of layers"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : ${WORK_DIR}"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version
echo "Analysis code: ${PY_SCRIPT}"
echo "Job dir      : ${JOB_DIR}"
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

test -f "${PY_SCRIPT}"
test -d "${JOB_DIR}"
test -f "${CHECKPOINT}"
test -d "${TEST_DIR}"

cd "${WORK_DIR}"

python -u "${PY_SCRIPT}" \
    --job_dir "${JOB_DIR}" \
    --checkpoint "${CHECKPOINT}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --expected_time 500 \
    --batch_size 64 \
    --num_workers 8 \
    --prefetch_factor 2 \
    --print_every 20 \
    --device auto \
    --dc_correction \
    --cosine_taper_ms 20 \
    --filter_low 20 \
    --filter_high 50 \
    --norm_x_excl_receivers 11 12

echo "============================================================"
echo "AI-20 MAPE-vs-layers complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
