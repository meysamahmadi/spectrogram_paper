#!/bin/bash
#SBATCH -J fwi_spec_s3_p001
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --account=miss
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail

mkdir -p logs

echo "============================================================"
echo "THREE-BRANCH FWI SPECTROGRAM TRAINING START"
echo "Hyperparameter tag: s3_p001_10_r0p1"
echo "Meaning          : init lr=0.001, reduce by 0.1 after 10 epochs of no val improvement"
echo "Optimizer        : Adam"
echo "Batch size       : 32"
echo "Early stop       : 20 epochs"
echo "Job ID           : ${SLURM_JOB_ID:-NA}"
echo "Job name         : ${SLURM_JOB_NAME:-NA}"
echo "Node             : ${SLURMD_NODENAME:-NA}"
echo "Working dir      : $PWD"
echo "Start time       : $(date)"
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

HP_TAG="s3_p001_10_r0p1"
RUN_NAME="vantassel_fwi_spectrogram_${HP_TAG}_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/projects/genfwiml/fwi_training_runs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"

echo "Train dir : ${TRAIN_DIR}"
echo "Val dir   : ${VAL_DIR}"
echo "Test dir  : ${TEST_DIR}"
echo "Output dir: ${OUTPUT_DIR}"

python train_vantassel_fwi_spectrogram_s3_p001_10_r0p1.py \
    --train_dir "${TRAIN_DIR}" \
    --val_dir "${VAL_DIR}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --epochs 100 \
    --batch_size 64 \
    --optimizer_name Adam \
    --lr 1e-3 \
    --weight_decay 1e-5 \
    --lr_reduce_patience 10 \
    --lr_reduce_factor 0.1 \
    --num_workers 4 \
    --expected_time 500 \
    --fs 1000 \
    --nperseg 64 \
    --noverlap 56 \
    --nfft 128 \
    --early_stop_patience 20 \
    --amp

echo "============================================================"
echo "THREE-BRANCH FWI SPECTROGRAM TRAINING COMPLETE"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
