#!/bin/bash
#SBATCH -J fwi_vb2025_spec_noaug
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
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

# This script keeps the same data/preprocessing/training recipe as the successful
# paper19/noaug run: MAE loss, no Vs normalization, no augmentation, Adam lr=0.001,
# batch size 32, 60 epochs, StepLR decay by 0.1 every 10 epochs.
# The intended change is still the model/input side: spectrogram branch + branch
# dropout + auxiliary branch heads so time, FFT, and spectrogram all learn useful features.

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

TRAIN_DIR="/projects/genfwiml/models_with_waveforms/training"
VAL_DIR="/projects/genfwiml/models_with_waveforms/validation"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

PY_SCRIPT="train_vantassel_paper19_noaug_spectrogram_contribution.py"
RUN_NAME="vb2025_spec_noaug_contribution_paper19_recipe_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/projects/genfwiml/fwi_training_runs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"

echo "============================================================"
echo "VB2025 spectrogram model: no augmentation / branch contribution"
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

echo "Train dir : ${TRAIN_DIR}"
echo "Val dir   : ${VAL_DIR}"
echo "Test dir  : ${TEST_DIR}"
echo "Script    : ${PY_SCRIPT}"
echo "Output    : ${OUTPUT_DIR}"
echo "Spectrogram: fs=1000, nperseg=64, noverlap=56, nfft=128"
echo "Contribution: branch dropout + auxiliary heads"
echo "============================================================"

test -d "${TRAIN_DIR}"
test -d "${VAL_DIR}"
test -d "${TEST_DIR}"
test -f "${PY_SCRIPT}"

python -u "${PY_SCRIPT}" \
    --train_dir "${TRAIN_DIR}" \
    --val_dir "${VAL_DIR}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --preset paper19_noaug \
    --epochs 60 \
    --batch_size 32 \
    --lr 0.001 \
    --weight_decay 0.0 \
    --adam_eps 1e-7 \
    --lr_step_epochs 10 \
    --lr_gamma 0.1 \
    --num_workers 8 \
    --prefetch_factor 2 \
    --print_every 100 \
    --expected_time 500 \
    --seed 7 \
    --fs 1000 \
    --nperseg 64 \
    --noverlap 56 \
    --nfft 128 \
    --p_drop_time_branch 0.25 \
    --p_drop_fft_branch 0.10 \
    --p_drop_spec_branch 0.00 \
    --aux_time_weight 0.03 \
    --aux_fft_weight 0.10 \
    --aux_spec_weight 0.30 \
    --do_permutation \
    --perm_repeats 3 \
    --perm_max_batches 0 \
    --max_test_plots 12

echo "============================================================"
echo "VB2025 spectrogram no-augmentation contribution run complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
