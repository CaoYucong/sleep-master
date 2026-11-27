
from pathlib import Path
import mne

folder = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "sleep-edf-database-expanded-1.0.0"
    / "sleep-cassette"
)

psg_path = folder / "SC4001E0-PSG.edf"
hyp_path = folder / "SC4001EC-Hypnogram.edf"

# Load PSG metadata (without loading entire recording)
raw = mne.io.read_raw_edf(
    psg_path,
    include=["EEG Fpz-Cz", "EEG Pz-Oz"],
    preload=False,
    verbose=False
)

print("Channels:", raw.ch_names)
print("Highpass:", raw.info["highpass"])
print("Lowpass:", raw.info["lowpass"])

# Read sleep-stage annotations
annotations = mne.read_annotations(hyp_path)

print("Sampling frequency:", raw.info["sfreq"], "Hz")
print("Channels:", raw.ch_names)
print("Duration:", raw.times[-1] / 3600, "hours")

print("\nSleep stages:")
print(set(annotations.description))

print("\n--- Time alignment ---")

print("PSG start:", raw.info["meas_date"])
print("Hypnogram origin:", annotations.orig_time)

raw.set_annotations(annotations)

print("\nFirst 5 aligned annotations:")
for ann in raw.annotations[:5]:
    print(ann)

n3_intervals = []

for ann in raw.annotations:
    if ann["description"] in ("Sleep stage 3", "Sleep stage 4"):
        n3_intervals.append(
            (ann["onset"], ann["duration"])
        )

print("\nNumber of N3 intervals:", len(n3_intervals))
print("First 5 N3 intervals:", n3_intervals[:5])


import numpy as np
import matplotlib.pyplot as plt

# ========================================
# Extract first N3 interval
# ========================================

fs = raw.info["sfreq"]

start_time = 31140
duration = 30

start_sample = int(round(start_time * fs))
stop_sample = int(round((start_time + duration) * fs))

# Read Fpz-Cz EEG channel
eeg = raw.get_data(
    picks=["EEG Fpz-Cz"],
    start=start_sample,
    stop=stop_sample
)[0]

# Convert volts to microvolts
eeg_uv = eeg * 1e6

# Relative time axis
t = np.arange(len(eeg_uv)) / fs

# ========================================
# Plot EEG
# ========================================

plt.figure(figsize=(14, 4))

plt.plot(
    t,
    eeg_uv,
    linewidth=0.8,
    color="steelblue"
)

plt.xlabel("Time (s)")
plt.ylabel("EEG amplitude (µV)")
plt.title("Real N3 EEG - Sleep-EDF Expanded (Fpz-Cz)")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("Number of samples:", len(eeg_uv))
print("Duration:", len(eeg_uv) / fs, "s")
print("Mean amplitude:", np.mean(eeg_uv), "µV")
print("RMS amplitude:", np.sqrt(np.mean(eeg_uv**2)), "µV")


from scipy.signal import welch
import numpy as np
import matplotlib.pyplot as plt

# EEG is already in microvolts
freqs, psd = welch(
    eeg_uv,
    fs=fs,
    window="hann",
    nperseg=int(10 * fs),
    noverlap=int(5 * fs),
    detrend="constant"
)

plt.figure(figsize=(11, 4))

plt.semilogy(
    freqs,
    psd,
    color="steelblue",
    linewidth=1.5
)

plt.axvspan(
    0.5, 1.0,
    color="orange",
    alpha=0.2,
    label="Slow oscillation band (0.5–1 Hz)"
)

plt.axvspan(
    1.0, 4.0,
    color="grey",
    alpha=0.15,
    label="Other delta frequencies (1–4 Hz)"
)

plt.xlim(0, 20)
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (µV²/Hz)")
plt.title("Power Spectral Density — N3 EEG")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

from scipy.integrate import trapezoid

def bandpower(freqs, psd, low, high):
    mask = (freqs >= low) & (freqs <= high)
    return trapezoid(psd[mask], freqs[mask])

p_so = bandpower(freqs, psd, 0.5, 1.0)
p_delta = bandpower(freqs, psd, 0.5, 4.0)
p_background = bandpower(freqs, psd, 4.0, 20.0)

print(f"SO power: {p_so:.2f} µV²")
print(f"Delta power: {p_delta:.2f} µV²")
print(f"4–20 Hz power: {p_background:.2f} µV²")

ratio_db = 10 * np.log10(p_so / p_background)

print(f"SO-to-background bandpower ratio: {ratio_db:.2f} dB")