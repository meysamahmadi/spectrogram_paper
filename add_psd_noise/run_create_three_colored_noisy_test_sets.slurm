#!/bin/bash
#SBATCH -J make_noisy_tests
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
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
export PYTHONWARNINGS="default"

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

# ============================================================
# Create three fixed colored-noise TEST sets only.
#
# The Python code is the same PSD/SNR HDF5 noise generator you used before,
# with one added option: --noise_multiplier.
#
# Clean input root:
#   /projects/genfwiml/models_with_waveforms
#
# Only the testing split is processed.
#
# Output folders to use later as --test_dir:
#   /projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/low/testing
#   /projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/medium/testing
#   /projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/high/testing
#
# Severity multipliers:
#   low    = 0.5
#   medium = 1.0
#   high   = 2.0
#
# Each level uses the same seed and the same file/sample order, so the random
# colored-noise phase sequence is controlled across levels. The main difference
# between levels is noise amplitude.
# ============================================================

WORK_DIR="/projects/genfwiml/meysam"
PY_SCRIPT="/projects/genfwiml/meysam/add_psd_noise/add_receiver_distance_psd_snr_noise_to_hdf5_with_multiplier.py"

INPUT_ROOT="/projects/genfwiml/models_with_waveforms"
OUTPUT_BASE="/projects/genfwiml/models_with_waveforms_colored_noise_severity_tests"

PSD_CSV="/projects/genfwiml/meysam/global_representative_psd_comparison.csv"
SNR_CSV="/projects/genfwiml/meysam/snr_stats_by_distance.csv"

run_level () {
    local LEVEL_NAME="$1"
    local MULTIPLIER="$2"
    local OUTPUT_ROOT="${OUTPUT_BASE}/${LEVEL_NAME}"

    echo "============================================================"
    echo "Creating colored-noise test set: ${LEVEL_NAME}"
    echo "Noise multiplier : ${MULTIPLIER}"
    echo "Input root       : ${INPUT_ROOT}"
    echo "Output root      : ${OUTPUT_ROOT}"
    echo "Test dir later   : ${OUTPUT_ROOT}/testing"
    echo "============================================================"

    python -u "${PY_SCRIPT}" \
        --input_root "${INPUT_ROOT}" \
        --output_root "${OUTPUT_ROOT}" \
        --splits testing \
        --psd_csv "${PSD_CSV}" \
        --snr_csv "${SNR_CSV}" \
        --waveform_dataset "data_after_utils/waveforms_r30" \
        --fs 1000 \
        --expected_receivers 24 \
        --expected_time 1000 \
        --receiver_distances_m 23 21 19 17 15 13 11 9 7 5 3 1 1 3 5 7 9 11 13 15 17 19 21 23 \
        --snr_definition signal_over_noise_linear \
        --psd_outside zero \
        --noise_multiplier "${MULTIPLIER}" \
        --num_example_samples 2 \
        --example_receivers 0 10 11 12 13 23 \
        --freq_plot_max_hz 150 \
        --seed 7 \
        --overwrite
}

echo "============================================================"
echo "Create low / medium / high colored-noise test folders"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : ${PWD}"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version
echo "Script       : ${PY_SCRIPT}"
echo "Input root   : ${INPUT_ROOT}"
echo "Output base  : ${OUTPUT_BASE}"
echo "PSD CSV      : ${PSD_CSV}"
echo "SNR CSV      : ${SNR_CSV}"
echo "============================================================"

python - <<'PY'
import h5py, numpy, matplotlib
print("packages OK")
PY

[[ -f "${PY_SCRIPT}" ]] || { echo "Missing PY_SCRIPT: ${PY_SCRIPT}"; exit 1; }
[[ -d "${INPUT_ROOT}/testing" ]] || { echo "Missing INPUT_ROOT/testing: ${INPUT_ROOT}/testing"; exit 1; }
[[ -f "${PSD_CSV}" ]] || { echo "Missing PSD_CSV: ${PSD_CSV}"; exit 1; }
[[ -f "${SNR_CSV}" ]] || { echo "Missing SNR_CSV: ${SNR_CSV}"; exit 1; }

cd "${WORK_DIR}"

run_level "low"    "0.5"
run_level "medium" "1.0"
run_level "high"   "2.0"

echo "============================================================"
echo "Colored-noise test-set creation complete"
echo "End time: $(date)"
echo "Use these folders later as --test_dir:"
echo "${OUTPUT_BASE}/low/testing"
echo "${OUTPUT_BASE}/medium/testing"
echo "${OUTPUT_BASE}/high/testing"
echo "============================================================"
