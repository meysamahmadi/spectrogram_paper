#!/bin/bash
#SBATCH -J fwi_spec_lr_sweep
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --account=miss
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH --array=0-12
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err

set -euo pipefail

mkdir -p logs

echo "============================================================"
echo "FWI SPECTROGRAM LR SWEEP START"
echo "Job ID          : ${SLURM_JOB_ID:-NA}"
echo "Array job ID    : ${SLURM_ARRAY_JOB_ID:-NA}"
echo "Array task ID   : ${SLURM_ARRAY_TASK_ID:-NA}"
echo "Job name        : ${SLURM_JOB_NAME:-NA}"
echo "Node            : ${SLURMD_NODENAME:-NA}"
echo "Working dir     : $PWD"
echo "Start time      : $(date)"
echo "============================================================"

module purge
module load python3

source /home/ahmadimh1998/.venvs/irfeat/bin/activate

echo "Python path:"
which python
python -V

echo "Checking packages:"
python -c "import h5py, numpy, scipy, torch; print('packages OK'); print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"

echo "Checking GPU:"
nvidia-smi || true

TRAIN_DIR="/projects/genfwiml/models_with_waveforms/training"
VAL_DIR="/projects/genfwiml/models_with_waveforms/validation"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

BASE_OUTPUT_DIR="/projects/genfwiml/fwi_training_runs/lr_sweep_spectrogram"

TRAINING_SCRIPT="train_vantassel_fwi_spectrogram_s3_p001_10_r0p1.py"

# 13 learning rates, matching #SBATCH --array=0-12
LR_LIST="1e-5,2e-5,3e-5,5e-5,1e-4,2e-4,3e-4,5e-4,7e-4,1e-3,2e-3,3e-3,5e-3"

echo "Train dir       : ${TRAIN_DIR}"
echo "Val dir         : ${VAL_DIR}"
echo "Test dir        : ${TEST_DIR}"
echo "Base output dir : ${BASE_OUTPUT_DIR}"
echo "Training script : ${TRAINING_SCRIPT}"
echo "LR list         : ${LR_LIST}"

python run_lr_sweep_vantassel_fwi.py \
    --training_script "${TRAINING_SCRIPT}" \
    --train_dir "${TRAIN_DIR}" \
    --val_dir "${VAL_DIR}" \
    --test_dir "${TEST_DIR}" \
    --base_output_dir "${BASE_OUTPUT_DIR}" \
    --lr_list "${LR_LIST}" \
    --epochs 100 \
    --batch_size 32 \
    --optimizer_name Adam \
    --weight_decay 1e-6 \
    --lr_reduce_patience 5 \
    --lr_reduce_factor 0.1 \
    --early_stop_patience 10 \
    --num_workers 4 \
    --seed 7 \
    --expected_time 500 \
    --fs 1000 \
    --nperseg 64 \
    --noverlap 56 \
    --nfft 128 \
    --amp

echo "============================================================"
echo "FWI SPECTROGRAM LR SWEEP COMPLETE"
echo "End time: $(date)"
echo "============================================================"