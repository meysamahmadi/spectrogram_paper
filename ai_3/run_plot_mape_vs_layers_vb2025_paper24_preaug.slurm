#!/bin/bash
#SBATCH -J mape_layers_p24
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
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

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

# ============================================================
# PATHS
# ============================================================

WORK_DIR="/projects/genfwiml/meysam/ai_3"

PY_SCRIPT="${WORK_DIR}/plot_mape_vs_layers_vb2025_paper24_preaug.py"

RUN_DIR="/projects/genfwiml/fwi_training_runs/vb2025_proposed_preaug_paper24_20260615_184922"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"
OUTPUT_DIR="${RUN_DIR}/mape_vs_layers_test"

# This training code saves best_model.pt and last_model.pt.
if [[ -f "${RUN_DIR}/best_model.pt" ]]; then
    CHECKPOINT="${RUN_DIR}/best_model.pt"
elif [[ -f "${RUN_DIR}/last_model.pt" ]]; then
    CHECKPOINT="${RUN_DIR}/last_model.pt"
else
    echo "ERROR: Could not find checkpoint in ${RUN_DIR}"
    echo "Checked:"
    echo "  best_model.pt"
    echo "  last_model.pt"
    exit 1
fi

echo "============================================================"
echo "VB2025 preaug/Paper24: MAPE versus number of layers"
echo "Job ID      : ${SLURM_JOB_ID:-NA}"
echo "Job name    : ${SLURM_JOB_NAME:-NA}"
echo "Node        : ${SLURMD_NODENAME:-NA}"
echo "Working dir : ${WORK_DIR}"
echo "Start time  : $(date)"
echo "Python      : $(which python)"
python --version
echo "Script      : ${PY_SCRIPT}"
echo "Run dir     : ${RUN_DIR}"
echo "Checkpoint  : ${CHECKPOINT}"
echo "Test dir    : ${TEST_DIR}"
echo "Output dir  : ${OUTPUT_DIR}"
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
test -d "${RUN_DIR}"
test -f "${CHECKPOINT}"
test -d "${TEST_DIR}"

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
    --device auto \
    --cosine_taper_ms 20 \
    --filter_low 20 \
    --filter_high 50 \
    --norm_x_excl_receivers 11 12

echo "============================================================"
echo "VB2025 preaug/Paper24 MAPE-vs-layers complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
