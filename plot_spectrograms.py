import h5py
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import spectrogram


# ============================================================
# User settings
# ============================================================

h5_file = "/projects/genfwiml/models_with_waveforms/training/samples_500_008.hdf5"

sample_index = 0
receiver_to_plot = 0

fs = 1000.0
expected_receivers = 24
expected_time = 500

output_dir = Path("sample_plots")
output_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# Helper functions
# ============================================================

def sanitize_waveform_shape(waveform, expected_receivers=24, expected_time=500):
    waveform = np.asarray(waveform)
    waveform = np.squeeze(waveform)

    if waveform.ndim != 2:
        raise ValueError(f"Expected 2D waveform after squeeze, got shape {waveform.shape}")

    if waveform.shape[0] == expected_receivers:
        pass
    elif waveform.shape[1] == expected_receivers:
        waveform = waveform.T
    else:
        raise ValueError(
            f"Cannot identify receiver dimension. "
            f"Expected {expected_receivers} receivers, got shape {waveform.shape}"
        )

    n_receivers, n_time = waveform.shape

    if n_receivers != expected_receivers:
        raise ValueError(f"Expected {expected_receivers} receivers, got {n_receivers}")

    if n_time > expected_time:
        waveform = waveform[:, :expected_time]
    elif n_time < expected_time:
        pad_width = expected_time - n_time
        waveform = np.pad(waveform, ((0, 0), (0, pad_width)), mode="constant")

    return waveform.astype(np.float32)


def dc_correct(waveform):
    mean = np.mean(waveform, axis=1, keepdims=True)
    return waveform - mean


def compute_rfft_amplitude(waveform, fs=1000.0):
    n_time = waveform.shape[-1]
    n_fft = n_time * 2 - 1

    fft_complex = np.fft.rfft(waveform, n=n_fft, axis=-1)
    fft_complex *= 2 / min(n_time, n_fft)

    fft_amp = np.abs(fft_complex)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    return freqs, fft_amp


def compute_single_receiver_spectrogram(
    signal,
    fs=1000.0,
    nperseg=64,
    noverlap=56,
    nfft=128,
):
    spec_freqs, spec_times, spec_amp = spectrogram(
        signal,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=False,
        scaling="density",
        mode="magnitude",
    )

    return spec_freqs, spec_times, spec_amp


def save_current_figure(filename_stem, dpi=300):
    png_path = output_dir / f"{filename_stem}.png"
    pdf_path = output_dir / f"{filename_stem}.pdf"

    plt.tight_layout()
    plt.savefig(png_path, dpi=dpi)
    plt.savefig(pdf_path)
    plt.show()
    plt.close()

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


# ============================================================
# Load one sample from HDF5 file
# ============================================================

h5_path = Path(h5_file)

if not h5_path.exists():
    raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

print("=" * 80)
print("Reading HDF5 file")
print("=" * 80)
print(f"File: {h5_path}")
print(f"Sample index: {sample_index}")
print(f"Receiver for spectrogram: {receiver_to_plot}")

with h5py.File(h5_path, "r") as f:
    print("\nTop-level keys:")
    for key in f.keys():
        print(f"  {key}")

    print("\nKeys inside data_after_utils:")
    for key in f["data_after_utils"].keys():
        print(f"  {key}")

    waveform_raw = f["data_after_utils"]["waveforms_r30"][sample_index]
    vs_raw = f["data_after_utils"]["vs"][sample_index]

print("\nRaw data shapes")
print(f"Raw waveform shape: {waveform_raw.shape}")
print(f"Raw Vs shape      : {vs_raw.shape}")


# ============================================================
# Prepare waveform
# ============================================================

waveform = sanitize_waveform_shape(
    waveform_raw,
    expected_receivers=expected_receivers,
    expected_time=expected_time,
)

waveform = dc_correct(waveform)

time = np.arange(waveform.shape[-1]) / fs

print("\nProcessed waveform")
print(f"Waveform shape: {waveform.shape}")
print(f"Waveform min  : {np.min(waveform)}")
print(f"Waveform max  : {np.max(waveform)}")
print(f"Waveform mean : {np.mean(waveform)}")


# ============================================================
# Compute FFT amplitude
# ============================================================

freqs, fft_amp = compute_rfft_amplitude(waveform, fs=fs)

print("\nFFT")
print(f"FFT amplitude shape: {fft_amp.shape}")
print(f"Frequency axis shape: {freqs.shape}")
print(f"Frequency min: {freqs.min()}")
print(f"Frequency max: {freqs.max()}")


# ============================================================
# Compute spectrogram for one receiver
# ============================================================

if receiver_to_plot < 0 or receiver_to_plot >= waveform.shape[0]:
    raise ValueError(
        f"receiver_to_plot must be between 0 and {waveform.shape[0] - 1}"
    )

signal = waveform[receiver_to_plot]

spec_freqs, spec_times, spec_amp = compute_single_receiver_spectrogram(
    signal,
    fs=fs,
    nperseg=64,
    noverlap=56,
    nfft=128,
)

print("\nSpectrogram")
print(f"Spectrogram amplitude shape: {spec_amp.shape}")
print(f"Spectrogram frequency axis : {spec_freqs.shape}")
print(f"Spectrogram time axis      : {spec_times.shape}")


# ============================================================
# Plot 1: Time-domain waveform for selected receivers
# ============================================================

selected_receivers = [0, 5, 10, 15, 20, 23]

plt.figure(figsize=(9, 4))

for rec in selected_receivers:
    plt.plot(time, waveform[rec], label=f"Receiver {rec}")

plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title(f"Time-domain waveform | sample {sample_index}")
plt.legend()
plt.grid(True, linestyle=":")

save_current_figure(f"sample_{sample_index}_time_waveform")


# ============================================================
# Plot 2: FFT amplitude for selected receivers
# ============================================================

plt.figure(figsize=(9, 4))

for rec in selected_receivers:
    plt.plot(freqs, fft_amp[rec], label=f"Receiver {rec}")

plt.xlabel("Frequency (Hz)")
plt.ylabel("FFT amplitude")
plt.title(f"Frequency-domain amplitude | sample {sample_index}")
plt.xlim(0, fs / 2)
plt.legend()
plt.grid(True, linestyle=":")

save_current_figure(f"sample_{sample_index}_fft_amplitude")


# ============================================================
# Plot 3: Spectrogram for one receiver
# ============================================================

plt.figure(figsize=(8, 5))

plt.pcolormesh(
    spec_times,
    spec_freqs,
    spec_amp,
    shading="auto",
)

plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.title(f"Spectrogram | sample {sample_index}, receiver {receiver_to_plot}")
plt.colorbar(label="Magnitude")

save_current_figure(f"sample_{sample_index}_receiver_{receiver_to_plot}_spectrogram")


# ============================================================
# Plot 4: All receivers as time-domain waveform image
# ============================================================

plt.figure(figsize=(9, 5))

plt.imshow(
    waveform,
    aspect="auto",
    origin="lower",
    extent=[time[0], time[-1], 0, waveform.shape[0] - 1],
)

plt.xlabel("Time (s)")
plt.ylabel("Receiver index")
plt.title(f"Waveform image | sample {sample_index}")
plt.colorbar(label="Amplitude")

save_current_figure(f"sample_{sample_index}_waveform_image")


# ============================================================
# Plot 5: FFT amplitude image for all receivers
# ============================================================

plt.figure(figsize=(9, 5))

plt.imshow(
    fft_amp,
    aspect="auto",
    origin="lower",
    extent=[freqs[0], freqs[-1], 0, fft_amp.shape[0] - 1],
)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Receiver index")
plt.title(f"FFT amplitude image | sample {sample_index}")
plt.colorbar(label="FFT amplitude")
plt.xlim(0, fs / 2)

save_current_figure(f"sample_{sample_index}_fft_image")


# ============================================================
# Final message
# ============================================================

print("\n" + "=" * 80)
print("Done.")
print(f"All plots saved in: {output_dir.resolve()}")
print("=" * 80)