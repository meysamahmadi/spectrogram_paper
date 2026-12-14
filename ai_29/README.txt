Spectrogram model: Runs A, B and D

Goal: make the Proposed Model work better on field data, whose spectrum differs from the simulations (field peaks at 45–60 Hz; simulations at 30–35 Hz).

Note: the OCT field data are already 3D→2D corrected. Keep APPLY_LINE_SOURCE_CORRECTION = False.

Files
train_vantassel_spectrogram_2dcnn_noaux_psd_snr_noise.py: training script with a new spectral tilt augmentation (off unless --spectral_tilt_aug).
run_vb2025_spec2d_20hz_fmax100.sh: Run A, the good 20 Hz run with the spectrogram up to 100 Hz (--spec_freq_max 100).
run_vb2025_spec2d_20hz_fmax100_tilt.sh: Run B, Run A + spectral tilt augmentation.
run_vb2025_spec2d_sameband.sh: Run D, Run A with the same band in all branches: time/FFT bandpass and spectrogram rows both 5–100 Hz (set by BAND_LOW / BAND_HIGH at the top).
estimate_spectral_tilt_cell.py: notebook cell that suggests the tilt range for Run B.
Steps
Run estimate_spectral_tilt_cell.py in the notebook; put its range into --spectral_tilt_min/max in the Run B Slurm file.
sbatch the three Slurm files (they can run at the same time).
In the prediction script, for ai_19_low_freq: new checkpoint path and a new COMMON_OUT_DIR, plus:
Runs A and B: TIME_BANDPASS_HZ = (20, 50), SPEC_SETTINGS freq_max = 100.
Run D: TIME_BANDPASS_HZ = (5, 100), SPEC_SETTINGS freq_min = 5, freq_max = 100.
Point the notebook's COMMON_ROOT to that folder and compare with the current model.

Fairness: Run A changes only the spectrogram branch. Runs B and D also change what the time/FFT branches are trained on, so if either is kept, Vantassel et al. (2022) and VB2025 must be retrained the same way (same augmentation for B, same 5–100 Hz bandpass for D).