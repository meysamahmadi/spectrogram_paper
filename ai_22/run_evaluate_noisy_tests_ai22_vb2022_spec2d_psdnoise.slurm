#!/bin/bash
#SBATCH -J noisy_eval_ai22
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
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
# AI-22 noisy-test evaluation
#
# Loads trained model from:
#   /projects/genfwiml/meysam/ai_22
# with a fallback to:
#   /projects/genfwiml/meysam/final_runs/ai_22
#
# Evaluates:
#   clean
#   low colored-noise test
#   medium colored-noise test
#   high colored-noise test
#
# Also saves:
#   metrics for each test dataset
#   predictions for each test dataset
#   layer-count + noise interaction
#   branch permutation under each test dataset
# ============================================================

WORK_DIR="/projects/genfwiml/meysam/ai_22"

JOB_DIR_PRIMARY="/projects/genfwiml/meysam/ai_22"
JOB_DIR_ALT="/projects/genfwiml/meysam/final_runs/ai_22"

PY_SCRIPT="${WORK_DIR}/evaluate_noisy_tests_ai22_vb2022_spec2d_psdnoise.py"

CLEAN_TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

LOW_TEST_DIR="/projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/low/testing"
MEDIUM_TEST_DIR="/projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/medium/testing"
HIGH_TEST_DIR="/projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/high/testing"

# Choose job/checkpoint directory.
if [[ -f "${JOB_DIR_PRIMARY}/best_model.pt" || -f "${JOB_DIR_PRIMARY}/best_model.pth" || -f "${JOB_DIR_PRIMARY}/last_model.pt" || -f "${JOB_DIR_PRIMARY}/last_model.pth" ]]; then
    JOB_DIR="${JOB_DIR_PRIMARY}"
elif [[ -f "${JOB_DIR_ALT}/best_model.pt" || -f "${JOB_DIR_ALT}/best_model.pth" || -f "${JOB_DIR_ALT}/last_model.pt" || -f "${JOB_DIR_ALT}/last_model.pth" ]]; then
    JOB_DIR="${JOB_DIR_ALT}"
else
    echo "ERROR: Could not find checkpoint in either:"
    echo "  ${JOB_DIR_PRIMARY}"
    echo "  ${JOB_DIR_ALT}"
    exit 1
fi

OUTPUT_DIR="${JOB_DIR}/noisy_test_evaluation"

# Find checkpoint.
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
    exit 1
fi

# Find original training script.
if [[ -f "${WORK_DIR}/train_vantassel_2022_arch_preaug_spectrogram_2dcnn_noaux_psd_snr_noise.py" ]]; then
    TRAIN_SCRIPT="${WORK_DIR}/train_vantassel_2022_arch_preaug_spectrogram_2dcnn_noaux_psd_snr_noise.py"
elif [[ -f "${JOB_DIR}/train_vantassel_2022_arch_preaug_spectrogram_2dcnn_noaux_psd_snr_noise.py" ]]; then
    TRAIN_SCRIPT="${JOB_DIR}/train_vantassel_2022_arch_preaug_spectrogram_2dcnn_noaux_psd_snr_noise.py"
elif [[ -f "/projects/genfwiml/meysam/train_vantassel_2022_arch_preaug_spectrogram_2dcnn_noaux_psd_snr_noise.py" ]]; then
    TRAIN_SCRIPT="/projects/genfwiml/meysam/train_vantassel_2022_arch_preaug_spectrogram_2dcnn_noaux_psd_snr_noise.py"
else
    echo "ERROR: Could not find train_vantassel_2022_arch_preaug_spectrogram_2dcnn_noaux_psd_snr_noise.py"
    exit 1
fi

echo "============================================================"
echo "AI-22 noisy-test evaluation"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : ${WORK_DIR}"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version
echo "Analysis code: ${PY_SCRIPT}"
echo "Train script : ${TRAIN_SCRIPT}"
echo "Job dir      : ${JOB_DIR}"
echo "Checkpoint   : ${CHECKPOINT}"
echo "Output dir   : ${OUTPUT_DIR}"
echo "Clean test   : ${CLEAN_TEST_DIR}"
echo "Low test     : ${LOW_TEST_DIR}"
echo "Medium test  : ${MEDIUM_TEST_DIR}"
echo "High test    : ${HIGH_TEST_DIR}"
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
[[ -f "${TRAIN_SCRIPT}" ]] || { echo "Missing TRAIN_SCRIPT: ${TRAIN_SCRIPT}"; exit 1; }
[[ -d "${JOB_DIR}" ]] || { echo "Missing JOB_DIR: ${JOB_DIR}"; exit 1; }
[[ -f "${CHECKPOINT}" ]] || { echo "Missing CHECKPOINT: ${CHECKPOINT}"; exit 1; }
[[ -d "${CLEAN_TEST_DIR}" ]] || { echo "Missing CLEAN_TEST_DIR: ${CLEAN_TEST_DIR}"; exit 1; }
[[ -d "${LOW_TEST_DIR}" ]] || { echo "Missing LOW_TEST_DIR: ${LOW_TEST_DIR}"; exit 1; }
[[ -d "${MEDIUM_TEST_DIR}" ]] || { echo "Missing MEDIUM_TEST_DIR: ${MEDIUM_TEST_DIR}"; exit 1; }
[[ -d "${HIGH_TEST_DIR}" ]] || { echo "Missing HIGH_TEST_DIR: ${HIGH_TEST_DIR}"; exit 1; }

cd "${WORK_DIR}"

python -u "${PY_SCRIPT}" \
    --job_dir "${JOB_DIR}" \
    --train_script "${TRAIN_SCRIPT}" \
    --checkpoint "${CHECKPOINT}" \
    --output_dir "${OUTPUT_DIR}" \
    --include_clean \
    --clean_test_dir "${CLEAN_TEST_DIR}" \
    --test_specs \
        "low:0.5:${LOW_TEST_DIR}" \
        "medium:1.0:${MEDIUM_TEST_DIR}" \
        "high:2.0:${HIGH_TEST_DIR}" \
    --expected_time 500 \
    --batch_size 64 \
    --num_workers 8 \
    --prefetch_factor 2 \
    --print_every 20 \
    --device auto \
    --seed 7 \
    --dc_correction \
    --cosine_taper_ms 20 \
    --filter_low 20 \
    --filter_high 50 \
    --norm_x_excl_receivers 11 12 \
    --spec_source preband \
    --spec_fs 1000 \
    --spec_nperseg 128 \
    --spec_noverlap 96 \
    --spec_nfft 128 \
    --spec_freq_min 5 \
    --spec_freq_max 150 \
    --spec_log_scale 50 \
    --spec_filter_low 5 \
    --spec_filter_high 120 \
    --use_branch_gates \
    --perm_repeats 5 \
    --save_predictions

echo "============================================================"
echo "AI-22 noisy-test evaluation complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
