
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Simulation parameters
# ==========================================

fs = 100             # Sampling frequency (Hz)
duration = 10        # Duration (s)

f = 0.8              # Slow-wave frequency (Hz)
A = 60               # Amplitude (microvolts)
phi0 = 0             # Initial phase (radians)

noise_std = 10       # Noise standard deviation (microvolts)
seed = 42            # For reproducibility

# ==========================================
# 2. Generate time vector
# ==========================================

t = np.arange(0, duration, 1 / fs)

# ==========================================
# 3. Generate clean EEG
# ==========================================

phase = 2 * np.pi * f * t + phi0

eeg_clean = A * np.cos(phase)

# ==========================================
# 4. Generate Gaussian white noise
# ==========================================

rng = np.random.default_rng(seed)

noise = rng.normal(
    loc=0,
    scale=noise_std,
    size=len(t)
)

# ==========================================
# 5. Add noise to EEG
# ==========================================

eeg_noisy = eeg_clean + noise

# ==========================================
# 6. Ground-truth positive peak times
# ==========================================

k = np.arange(-1, int(np.ceil(f * duration)) + 2)

peak_times = (2 * np.pi * k - phi0) / (2 * np.pi * f)

peak_times = peak_times[
    (peak_times >= 0) & (peak_times < duration)
]

# ==========================================
# 7. Save simulation data
# ==========================================

np.savez(
    "synthetic_eeg_noisy.npz",
    time=t,
    eeg_clean=eeg_clean,
    eeg_noisy=eeg_noisy,
    noise=noise,
    phase=phase,
    peak_times=peak_times,
    fs=fs,
    noise_std=noise_std
)

# ==========================================
# 8. Plot results
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    t,
    eeg_noisy,
    color="steelblue",
    linewidth=1,
    alpha=0.7,
    label="Noisy EEG"
)

plt.plot(
    t,
    eeg_clean,
    color="black",
    linewidth=2,
    label="Clean EEG (ground truth)"
)

plt.scatter(
    peak_times,
    A * np.ones_like(peak_times),
    color="orange",
    s=35,
    zorder=5,
    label="Ground-truth positive peaks"
)

plt.xlabel("Time (s)")
plt.ylabel("EEG amplitude (µV)")
plt.title("Synthetic EEG with Gaussian White Noise")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
