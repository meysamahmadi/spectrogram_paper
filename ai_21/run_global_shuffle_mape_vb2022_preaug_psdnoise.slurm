#!/bin/bash
#SBATCH --job-name=perm_all_vb2022
#SBATCH --account=miss
#SBATCH --partition=l40s_normal_q
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/projects/genfwiml/meysam/slurm_logs/perm_all_vb2022_%j.out
#SBATCH --error=/projects/genfwiml/meysam/slurm_logs/perm_all_vb2022_%j.err

set -euo pipefail

mkdir -p /projects/genfwiml/meysam/slurm_logs

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONWARNINGS="default"

echo "============================================================"
echo "Job started on: $(date)"
echo "Job ID        : ${SLURM_JOB_ID}"
echo "Node          : $(hostname)"
echo "Submit dir    : ${SLURM_SUBMIT_DIR}"
echo "============================================================"

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

PY_SCRIPT="${SLURM_SUBMIT_DIR}/global_shuffle_mape_vb2022_preaug_psdnoise.py"
TRAIN_SCRIPT="/projects/genfwiml/meysam/ai_21/train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py"
CHECKPOINT="/projects/genfwiml/meysam/final_runs/ai_21/best_model.pt"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"
OUT_DIR="/projects/genfwiml/meysam/permutation_tests_vb2022_global_shuffle"

[[ -f "${PY_SCRIPT}" ]] || { echo "Missing PY_SCRIPT: ${PY_SCRIPT}"; exit 1; }
[[ -f "${TRAIN_SCRIPT}" ]] || { echo "Missing TRAIN_SCRIPT: ${TRAIN_SCRIPT}"; exit 1; }
[[ -f "${CHECKPOINT}" ]] || { echo "Missing CHECKPOINT: ${CHECKPOINT}"; exit 1; }
[[ -d "${TEST_DIR}" ]] || { echo "Missing TEST_DIR: ${TEST_DIR}"; exit 1; }

mkdir -p "${OUT_DIR}"

which python
python --version
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY
nvidia-smi || true

echo "============================================================"
echo "Running global full-input shuffle MAPE test"
echo "============================================================"

cd "${SLURM_SUBMIT_DIR}"

python -u "${PY_SCRIPT}" \
  --train_script "${TRAIN_SCRIPT}" \
  --checkpoint "${CHECKPOINT}" \
  --test_dir "${TEST_DIR}" \
  --output_dir "${OUT_DIR}" \
  --batch_size 64 \
  --num_workers 8 \
  --expected_time 500 \
  --seed 7 \
  --repeats 5 \
  --shuffle_mode sample_time_channel

# Notes:
# --shuffle_mode sample_time_channel = shuffle all 24 x 500 time-domain values inside each sample.
# This is the recommended full permutation for the 2022 model because it uses only channel 0.
#
# For an even more destructive test that mixes time and FFT channels, use:
#   --shuffle_mode sample_all_channels
#
# For batch-wide shuffling instead of per-sample shuffling, use:
#   --shuffle_mode batch_time_channel

echo "============================================================"
echo "Job finished on: $(date)"
echo "Output saved in: ${OUT_DIR}"
echo "============================================================"
