#!/bin/bash
#SBATCH --job-name=real_shots_stack_pred
#SBATCH --account=miss
#SBATCH --partition=l40s_normal_q
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=/projects/genfwiml/meysam/slurm_predict_shots_vs_stacked_%j.out
#SBATCH --error=/projects/genfwiml/meysam/slurm_predict_shots_vs_stacked_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ahmadimh1998@vt.edu

set -euo pipefail

# ============================================================
# User paths
# ============================================================
PY_SCRIPT="/projects/genfwiml/meysam/predict_real_shots_vs_stacked_6models.py"

UNSTACKED_NPZ="/projects/genfwiml/meysam/real_field_data_numpy/OCT18_A4_16_to_20_unstacked_prediction_waveforms.npz"
STACKED_NPZ="/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz"

FINAL_RUNS_ROOT="/projects/genfwiml/meysam/final_runs"
SCRIPT_ROOT="/projects/genfwiml/meysam"
OUT_DIR="/projects/genfwiml/meysam/real_field_ai_predictions_OCT18_A4_unstacked_vs_stacked"

# For OCT18_A4 in the stacked 7-array NPZ, zero-based index is 3.
# If your stacked NPZ contains only OCT18_A4, change this to 0.
STACKED_SAMPLE_INDEX=3

# ============================================================
# Environment
# ============================================================
echo "============================================================"
echo "Job started on: $(hostname)"
echo "Date: $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "============================================================"

if [[ -f "/home/ahmadimh1998/.venvs/irfeat/bin/activate" ]]; then
    source "/home/ahmadimh1998/.venvs/irfeat/bin/activate"
else
    echo "ERROR: Could not find /home/ahmadimh1998/.venvs/irfeat/bin/activate"
    echo "Edit this SLURM file to activate the correct Python environment."
    exit 1
fi

python - <<'PY'
import sys
print("Python:", sys.executable)
try:
    import torch
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
except Exception as exc:
    print("Torch check failed:", exc)
PY

# ============================================================
# Checks
# ============================================================
[[ -f "${PY_SCRIPT}" ]] || { echo "Missing PY_SCRIPT: ${PY_SCRIPT}"; exit 1; }
[[ -f "${UNSTACKED_NPZ}" ]] || { echo "Missing UNSTACKED_NPZ: ${UNSTACKED_NPZ}"; exit 1; }
[[ -f "${STACKED_NPZ}" ]] || { echo "Missing STACKED_NPZ: ${STACKED_NPZ}"; exit 1; }
[[ -d "${FINAL_RUNS_ROOT}" ]] || { echo "Missing FINAL_RUNS_ROOT: ${FINAL_RUNS_ROOT}"; exit 1; }
[[ -d "${SCRIPT_ROOT}" ]] || { echo "Missing SCRIPT_ROOT: ${SCRIPT_ROOT}"; exit 1; }

mkdir -p "${OUT_DIR}"

# ============================================================
# Run prediction
# ============================================================
python "${PY_SCRIPT}" \
    --unstacked_npz "${UNSTACKED_NPZ}" \
    --unstacked_key auto \
    --unstacked_indices 0 1 2 3 4 \
    --stacked_npz "${STACKED_NPZ}" \
    --stacked_key auto \
    --stacked_sample_index "${STACKED_SAMPLE_INDEX}" \
    --column_labels "Shot 1" "Shot 2" "Shot 3" "Shot 4" "Shot 5" "Stacked" \
    --final_runs_root "${FINAL_RUNS_ROOT}" \
    --script_root "${SCRIPT_ROOT}" \
    --output_dir "${OUT_DIR}" \
    --device auto \
    --strict_load \
    --vmin 0 \
    --vmax 2000

echo "============================================================"
echo "Job finished: $(date)"
echo "Outputs saved in: ${OUT_DIR}"
echo "============================================================"
