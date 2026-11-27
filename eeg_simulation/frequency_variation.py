
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
from scipy.integrate import cumulative_trapezoid

# Parameters
fs, duration = 100, 30
t = np.arange(0, duration, 1 / fs)

f0, sigma_f = 0.8, 0.08       # Frequency (Hz)
A0, sigma_A = 60, 0.25        # Amplitude (µV), relative variation
cutoff = 0.1                  # Modulation cutoff (Hz)
rng = np.random.default_rng(42)

# Generate low-pass Gaussian noise
def smooth_noise():
    padding = 60  # seconds on each side

    n = int((duration + 2 * padding) * fs)
    noise = rng.standard_normal(n)

    sos = butter(
        2, cutoff,
        btype="lowpass",
        fs=fs,
        output="sos"
    )

    filtered = sosfiltfilt(sos, noise)

    # Remove the beginning and end
    start = int(padding * fs)
    filtered = filtered[start:start + len(t)]

    # Normalise
    filtered = filtered - filtered.mean()
    filtered = filtered / filtered.std()

    return filtered

# Frequency modulation
frequency = np.clip(f0 + sigma_f * smooth_noise(), 0.5, 1.0)
phase = 2 * np.pi * cumulative_trapezoid(frequency, t, initial=0)

# Amplitude modulation (independent random process)
amplitude = A0 * np.exp(sigma_A * smooth_noise() - sigma_A**2 / 2)

# Synthetic EEG
eeg = amplitude * np.cos(phase)

# Save
np.savez(
    "synthetic_eeg.npz",
    time=t,
    eeg=eeg,
    frequency=frequency,
    amplitude=amplitude,
    phase=phase,
    fs=fs
)

# Plot
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

axes[0].plot(t, frequency)
axes[0].set_ylabel("Frequency (Hz)")
axes[0].set_title("Frequency Modulation")

axes[1].plot(t, amplitude)
axes[1].set_ylabel("Amplitude (µV)")
axes[1].set_title("Amplitude Modulation")

axes[2].plot(t, eeg, label="Synthetic EEG")
axes[2].plot(t, amplitude, "--", alpha=0.5, label="+Envelope")
axes[2].plot(t, -amplitude, "--", alpha=0.5, label="-Envelope")
axes[2].set_ylabel("EEG (µV)")
axes[2].set_xlabel("Time (s)")
axes[2].set_title("Frequency & Amplitude Modulated EEG")
axes[2].legend()

for ax in axes:
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()
