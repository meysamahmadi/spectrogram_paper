#!/bin/bash
#SBATCH -J infer_vb2025_spec_field
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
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

# Set this to the output folder from the spectrogram training run.
# Example name from the training SLURM I wrote:
# /projects/genfwiml/fwi_training_runs/vb2025_spec_noaug_paper19_recipe_YYYYMMDD_HHMMSS
RUN_DIR="/projects/genfwiml/fwi_training_runs/vb2025_spec_noaug_paper19_recipe_20260612_121241"

PY_SCRIPT="infer_vb2025_noaug_spectrogram_real_field.py"

REAL_FIELD_LISOUSI="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy"
REAL_FIELD_RAW="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy"

echo "============================================================"
echo "VB2025 SPECTROGRAM REAL-FIELD INFERENCE"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : $PWD"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version

echo "Checking packages/GPU"
python - <<'PY'
import numpy, scipy, torch, matplotlib
print('packages OK')
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
PY
nvidia-smi || true

echo "Run dir       : ${RUN_DIR}"
echo "Python script : ${PY_SCRIPT}"
echo "Lisousi file  : ${REAL_FIELD_LISOUSI}"
echo "Raw file      : ${REAL_FIELD_RAW}"
echo "============================================================"

test -f "${PY_SCRIPT}"
test -d "${RUN_DIR}"
test -f "${RUN_DIR}/best_model.pt"
test -f "${REAL_FIELD_LISOUSI}"
test -f "${REAL_FIELD_RAW}"

python -u "${PY_SCRIPT}" \
    --run_dir "${RUN_DIR}" \
    --checkpoint_name best_model.pt \
    --output_subdir real_field_predictions_spectrogram_from_best \
    --real_field_files "${REAL_FIELD_LISOUSI}" "${REAL_FIELD_RAW}" \
    --expected_time 500 \
    --pad_time_ms 20 \
    --batch_size 32 \
    --max_plots 20 \
    --device cuda

echo "============================================================"
echo "VB2025 SPECTROGRAM REAL-FIELD INFERENCE COMPLETE"
echo "End time: $(date)"
echo "Output saved in: ${RUN_DIR}/real_field_predictions_spectrogram_from_best"
echo "============================================================"
