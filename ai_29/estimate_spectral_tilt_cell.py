# ============================================================
# How much spectral tilt separates the field data from the simulations?
# Fits   field spectrum / simulated spectrum  ~  (f / 35 Hz)^alpha   over 15-80 Hz,
# for each of the seven OCT arrays. The result sets --spectral_tilt_min / --spectral_tilt_max
# in run_vb2025_spec2d_20hz_fmax100_tilt.sh. Nothing is trained or changed here.
# ============================================================

from pathlib import Path
import glob

import h5py
import numpy as np
import matplotlib.pyplot as plt

FIELD_NPZ = Path("/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz")
FIELD_KEY = "prediction_waveforms_raw_full"     # already 3D->2D corrected (despite the name), as the models use it
SYNTH_DIR = Path("/projects/genfwiml/models_with_waveforms/testing")
N_SYNTH = 300                                    # simulated gathers averaged
FIT_HZ = (15.0, 80.0)                            # where both have energy
REF_HZ = 35.0                                    # same as --spectral_tilt_ref_hz
FS, N_TIME, TAPER_MS = 1000.0, 500, 20.0
KEEP = [i for i in range(24) if i not in (11, 12)]


def prepare(w):
    """first 500 samples, DC removal, 20 ms cosine taper (as the model), receivers x time"""
    w = np.asarray(w, dtype=np.float64)
    w = w if w.shape[0] == 24 else w.T
    w = w[:, :N_TIME] - w[:, :N_TIME].mean(axis=1, keepdims=True)
    k = int(TAPER_MS * 2)
    taper = 0.5 * (1 - np.cos(np.linspace(0, np.pi, k)))
    window = np.ones(N_TIME)
    window[:k], window[-k:] = taper, taper[::-1]
    return w * window


def mean_spectrum(w):
    """mean amplitude spectrum of the 22 receivers, scaled to its peak (removes overall level)"""
    a = np.abs(np.fft.rfft(prepare(w)[KEEP], axis=-1)).mean(axis=0)
    return a / a.max()


freqs = np.fft.rfftfreq(N_TIME, 1 / FS)
fit = (freqs >= FIT_HZ[0]) & (freqs <= FIT_HZ[1])
x = np.log(freqs[fit] / REF_HZ)

# simulations
synth = []
for path in sorted(glob.glob(str(SYNTH_DIR / "*.hdf5"))):
    with h5py.File(path, "r") as f:
        ds = f["data_after_utils"]["waveforms_r30"]
        for i in range(min(ds.shape[0], N_SYNTH - len(synth))):
            synth.append(mean_spectrum(np.squeeze(ds[i])))
    if len(synth) >= N_SYNTH:
        break
s_mean = np.mean(synth, axis=0)
print(f"Simulated reference: mean of {len(synth)} gathers")

# field arrays
field = np.load(FIELD_NPZ, allow_pickle=True)[FIELD_KEY]
alphas = []
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
print(f"\nFitted alpha per array ({FIT_HZ[0]:g}-{FIT_HZ[1]:g} Hz; field = simulated x (f/{REF_HZ:g} Hz)^alpha)")
for i in range(field.shape[0]):
    a_field = mean_spectrum(field[i])
    y = np.log(a_field[fit] / s_mean[fit])
    alpha, c = np.polyfit(x, y, 1)
    alphas.append(alpha)
    print(f"  Array {i + 1}: alpha = {alpha:.2f}")
    ax[0].semilogy(freqs, a_field, color="0.6", lw=1, label="field arrays" if i == 0 else None)
    ax[1].plot(freqs[fit], y, color="0.6", lw=1, label="field / simulated" if i == 0 else None)
    ax[1].plot(freqs[fit], alpha * x + c, color="#2a78d6", lw=1, ls="--", label="fit" if i == 0 else None)
ax[0].semilogy(freqs, s_mean, color="#eb6834", lw=2, label="simulated, mean")
ax[0].set(xlim=(0, 150), ylim=(1e-3, 1.5), xlabel="Frequency (Hz)", ylabel="Mean amplitude (scaled to peak)",
          title="Mean spectra")
ax[1].set(xlabel="Frequency (Hz)", ylabel="log(field / simulated)", title="Ratio and power-law fit")
for a in ax:
    a.legend(frameon=False, fontsize=8)
plt.show()

lo, hi = min(alphas), max(alphas)
print(f"\nalpha over the seven arrays: {lo:.2f} to {hi:.2f} (mean {np.mean(alphas):.2f})")
print(f"Suggested range for training: --spectral_tilt_min {min(-0.5, lo - 0.5):.1f} "
      f"--spectral_tilt_max {hi + 0.5:.1f}")
print("(the range covers the simulations themselves (alpha = 0) and every array, with 0.5 to spare)")
