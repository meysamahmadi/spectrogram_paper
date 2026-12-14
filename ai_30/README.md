Spectrogram model: two sets of runs (5–100 Hz and 20–100 Hz)

Goal: make the Proposed Model work better on field data, whose spectrum differs from the simulations (field peaks at 45–60 Hz; simulations at 30–35 Hz; field has almost nothing below 20 Hz).

Note: the OCT field data are already 3D→2D corrected. Keep APPLY_LINE_SOURCE_CORRECTION = False.

Runs
Run	Slurm file	Time/FFT band	Spectrogram	Tilt aug
A (5 Hz set)	run_vb2025_spec2d_20hz_fmax100.sh	20–50 Hz	5–100 Hz	no
B (5 Hz set)	run_vb2025_spec2d_20hz_fmax100_tilt.sh	20–50 Hz	5–100 Hz	yes
D (5 Hz set)	run_vb2025_spec2d_sameband.sh with BAND_LOW=5	5–100 Hz	5–100 Hz	no
A20	run_A20_spec20_100.sh	20–50 Hz	20–100 Hz	no
B20	run_B20_spec20_100_tilt.sh	20–50 Hz	20–100 Hz	yes
D20	run_D20_all20_100.sh	20–100 Hz	20–100 Hz	no
E20	run_E20_all20_100_tilt.sh	20–100 Hz	20–100 Hz	yes

All other settings are those of the good 20 Hz run. Spectrograms use 128-sample windows and no bandpass (preband). The tilt runs use the range from estimate_spectral_tilt_cell.py (default -0.5 to 3.0); use the same range in B, B20 and E20.

Testing a run on the field data

In the prediction script, for ai_19_low_freq: the run's best_model.pt, a new COMMON_OUT_DIR, and

Run	TIME_BANDPASS_HZ	SPEC_SETTINGS freq_min / freq_max
A, B	(20, 50)	5 / 100
D	(5, 100)	5 / 100
A20, B20	(20, 50)	20 / 100
D20, E20	(20, 100)	20 / 100

The script stops if these don't match the checkpoint. Then point the notebook's COMMON_ROOT to the new folder.

Fairness

A and A20 change only the spectrogram branch. B/B20/E20 (augmentation) and D/D20/E20 (time/FFT band) also change what the other two models would see, so if one of them is kept, Vantassel et al. (2022) and VB2025 must be retrained the same way.