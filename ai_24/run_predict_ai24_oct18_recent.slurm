#!/bin/bash
#SBATCH -J pred_ai24_oct_recent
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --account=miss
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH --chdir=/projects/genfwiml/meysam/ai_24
#SBATCH -o /projects/genfwiml/meysam/ai_24/logs/%x_%j.out
#SBATCH -e /projects/genfwiml/meysam/ai_24/logs/%x_%j.err

set -euo pipefail

EXP_DIR="/projects/genfwiml/meysam/ai_24"
mkdir -p "${EXP_DIR}/logs"

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONWARNINGS="default"

RUN_DIR="/projects/genfwiml/meysam/ai_24/runs/vb2025_spec2d_psd_snr_noise_learned_depthloss_20260820_165533"

PY_SCRIPT="${EXP_DIR}/predict_ai24_oct18_recent.py"
TRAIN_SCRIPT="${EXP_DIR}/train_vb2025_spec2d_psdnoise_learned_depthloss.py"

OCT_NPZ="/projects/genfwiml/meysam/OCT_18_data/real_field_data_numpy/OCT18_7arrays_before_after_stacking_model_independent.npz"

RECENT_NPZ="/projects/genfwiml/meysam/drillfield_noisy_test_2026_08_19/real_field_data_numpy/drillfield_noisy_before_after_stacking_model_independent.npz"

OUT_DIR="${RUN_DIR}/predictions_oct18_recent_lisousi"

echo "============================================================"
echo "Predict ai_24 learned-depth-loss model on OCT18 and recent drillfield"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : $PWD"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version
echo "Run dir      : ${RUN_DIR}"
echo "Python script: ${PY_SCRIPT}"
echo "Train script : ${TRAIN_SCRIPT}"
echo "OCT NPZ      : ${OCT_NPZ}"
echo "Recent NPZ   : ${RECENT_NPZ}"
echo "Output       : ${OUT_DIR}"
echo "============================================================"

echo "Checking packages and GPU"
python - <<'PY'
import numpy, scipy, torch, matplotlib, pandas
print("packages OK")
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
nvidia-smi || true

test -f "${PY_SCRIPT}"
test -f "${TRAIN_SCRIPT}"
test -d "${RUN_DIR}"
test -f "${RUN_DIR}/best_model.pt"
test -f "${RUN_DIR}/config.json"
test -f "${OCT_NPZ}"
test -f "${RECENT_NPZ}"

python -m py_compile "${PY_SCRIPT}"

python -u "${PY_SCRIPT}" \
    --run_dir "${RUN_DIR}" \
    --train_script "${TRAIN_SCRIPT}" \
    --oct_npz "${OCT_NPZ}" \
    --recent_npz "${RECENT_NPZ}" \
    --lisousi_key lisousi_waveforms_full \
    --out_dir "${OUT_DIR}" \
    --batch_size 32 \
    --vmin 0 \
    --vmax 1000 \
    --cmap gist_earth_r \
    --x_min 0 \
    --x_max 50

echo "============================================================"
echo "Prediction complete"
echo "End time: $(date)"
echo "Results saved in: ${OUT_DIR}"
echo "============================================================"
