#!/bin/bash
#SBATCH -J all6_oct_ai25_s4
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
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
export PYTHONWARNINGS="default"

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

# ============================================================
# OCT field predictions: AI14, AI1, AI16, AI21, AI20, AI25
# AI25 = Section 4 variable-hop learnable STFT, optimized with MAE.
# Do NOT use the old Section-3-only export Python script with this run.
# ============================================================

PY_SCRIPT="/projects/genfwiml/meysam/run_all6_common_prediction_exports_oct_array4_ai25_section4.py"

# Separate result folder so earlier OCT exports remain intact.
COMMON_OUT_DIR="/projects/genfwiml/meysam/common_ai_prediction_outputs_ai25_s4_mae"

# OCT stacked seven-array file; Array 4 = zero-based index 3.
OCT_ARRAYS_NPZ="/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz"
OCT_ARRAYS_KEY=""
ROBUSTNESS_NPZ="${OCT_ARRAYS_NPZ}"
ROBUSTNESS_KEY=""
ROBUSTNESS_ARRAY4_INDEX=3

# OCT Array 4 five individual shots 16.dat to 20.dat.
UNSTACKED_NPZ="/projects/genfwiml/meysam/real_field_data_numpy/OCT18_A4_16_to_20_unstacked_prediction_waveforms.npz"
UNSTACKED_KEY=""
UNSTACKED_INDICES="0 1 2 3 4"

STACKED_NPZ="${OCT_ARRAYS_NPZ}"
STACKED_KEY=""
STACKED_INDEX=3

HVSR_CSV="/projects/genfwiml/meysam/array_4_depth_profile.csv"

CHECKPOINT_AI14="/projects/genfwiml/meysam/final_runs/ai_14/best_model.pt"
CHECKPOINT_AI1="/projects/genfwiml/meysam/final_runs/ai_1/best_model.pt"
CHECKPOINT_AI16="/projects/genfwiml/meysam/final_runs/ai_16/best_model.pt"
CHECKPOINT_AI21="/projects/genfwiml/meysam/final_runs/ai_21/best_model.pt"
CHECKPOINT_AI20="/projects/genfwiml/meysam/final_runs/ai_20/best_model.pt"
CHECKPOINT_AI25="/projects/genfwiml/meysam/final_runs/ai_25/best_model.pt"

BATCH_SIZE=32
VMIN=0
VMAX=1000

# ============================================================
# Checks and logging
# ============================================================
echo "============================================================"
echo "OCT all-six predictions | AI25 Section-4 variable-hop STFT | MAE"
echo "Job ID     : ${SLURM_JOB_ID:-NA}"
echo "Node       : ${SLURMD_NODENAME:-NA}"
echo "Start      : $(date)"
echo "Python     : $(which python)"
python --version
python - <<'PY'
import numpy, scipy, torch, matplotlib
print('packages OK | torch', torch.__version__, '| CUDA', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
PY
nvidia-smi || true

echo "Exporter   : ${PY_SCRIPT}"
echo "AI25 ckpt  : ${CHECKPOINT_AI25}"
echo "Output     : ${COMMON_OUT_DIR}"
echo "============================================================"

for file in \
    "${PY_SCRIPT}" \
    "${OCT_ARRAYS_NPZ}" \
    "${UNSTACKED_NPZ}" \
    "${CHECKPOINT_AI14}" \
    "${CHECKPOINT_AI1}" \
    "${CHECKPOINT_AI16}" \
    "${CHECKPOINT_AI21}" \
    "${CHECKPOINT_AI20}" \
    "${CHECKPOINT_AI25}"; do
    if [[ ! -f "$file" ]]; then
        echo "ERROR: Required file not found: $file" >&2
        exit 1
    fi
done

if [[ ! -f "${HVSR_CSV}" ]]; then
    echo "WARNING: HVSR CSV not found; plots will omit the HVSR overlay."
fi

# Fail early if checkpoint is the old Section-3 model or a non-MAE run.
python - "${CHECKPOINT_AI25}" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
cfg = ck.get('config', {})
fixed = cfg.get('fixed_baseline_configuration')
extra = cfg.get('learnable_stft_configuration')
if not isinstance(fixed, dict) or not isinstance(extra, dict):
    raise RuntimeError('AI25 checkpoint is not a Section-4 standalone training checkpoint')
if str(extra.get('objective', 'mae')).lower() != 'mae':
    raise RuntimeError(f"Expected MAE-optimized AI25, found {extra.get('objective')!r}")
state = ck.get('model_state_dict', {})
assert 'learnable_stft.theta_raw' in state and 'core.branch3.0.weight' in state, 'AI25 weight keys do not match Section-4 model'
print('AI25 Section-4 / MAE checkpoint structure: OK')
PY

python -u "${PY_SCRIPT}" \
    --common_out_dir "${COMMON_OUT_DIR}" \
    --oct_arrays_npz "${OCT_ARRAYS_NPZ}" \
    --oct_arrays_key "${OCT_ARRAYS_KEY}" \
    --robustness_npz "${ROBUSTNESS_NPZ}" \
    --robustness_key "${ROBUSTNESS_KEY}" \
    --robustness_array4_index "${ROBUSTNESS_ARRAY4_INDEX}" \
    --unstacked_npz "${UNSTACKED_NPZ}" \
    --unstacked_key "${UNSTACKED_KEY}" \
    --unstacked_indices ${UNSTACKED_INDICES} \
    --stacked_npz "${STACKED_NPZ}" \
    --stacked_key "${STACKED_KEY}" \
    --stacked_index "${STACKED_INDEX}" \
    --hvsr_csv "${HVSR_CSV}" \
    --checkpoint_ai14 "${CHECKPOINT_AI14}" \
    --checkpoint_ai1 "${CHECKPOINT_AI1}" \
    --checkpoint_ai16 "${CHECKPOINT_AI16}" \
    --checkpoint_ai21 "${CHECKPOINT_AI21}" \
    --checkpoint_ai20 "${CHECKPOINT_AI20}" \
    --checkpoint_ai25 "${CHECKPOINT_AI25}" \
    --batch_size "${BATCH_SIZE}" \
    --vmin "${VMIN}" \
    --vmax "${VMAX}"

echo "============================================================"
echo "All six OCT prediction exports completed: $(date)"
echo "Results saved in: ${COMMON_OUT_DIR}"
echo "============================================================"
