
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

from pathlib import Path
from scipy.signal import butter, sosfiltfilt, find_peaks

# ==========================================
# 1. Configuration
# ==========================================

DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "sleep-edf-database-expanded-1.0.0"
    / "sleep-cassette"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = "EEG Fpz-Cz"
FREQ_RANGE = (0.5, 1.0)
MIN_N3_DURATION = 30

# ==========================================
# 2. Find PSG / Hypnogram pairs
# ==========================================

psg_files = sorted(DATA_DIR.glob("*-PSG.edf"))

pairs = []

for psg in psg_files:
    prefix = psg.name[:6]

    hyp_files = list(
        DATA_DIR.glob(f"{prefix}*-Hypnogram.edf")
    )

    if len(hyp_files) == 1:
        pairs.append((psg, hyp_files[0]))
    else:
        print(f"Skipping unmatched PSG: {psg.name}")

print(f"Found {len(pairs)} PSG/Hypnogram pairs")

# ==========================================
# 3. Filtering
# ==========================================

# Note: offline zero-phase filtering
sos = butter(
    4,
    FREQ_RANGE,
    btype="bandpass",
    fs=100,
    output="sos"
)

# ==========================================
# 4. Analyse one recording
# ==========================================

def analyse_recording(psg_path, hyp_path):

    raw = mne.io.read_raw_edf(
        psg_path,
        include=[CHANNEL],
        preload=False,
        verbose=False
    )

    raw.set_annotations(
        mne.read_annotations(hyp_path),
        verbose=False
    )

    fs = raw.info["sfreq"]

    if fs != 100:
        raise ValueError(
            f"Unexpected sampling rate: {fs}"
        )

    # Collect Stage 3 / Stage 4 intervals
    intervals = sorted([
        (float(a["onset"]), float(a["onset"] + a["duration"]))
        for a in raw.annotations
        if a["description"] in (
            "Sleep stage 3",
            "Sleep stage 4"
        )
    ])

    # Merge adjacent N3 intervals
    merged = []

    for start, end in intervals:

        if not merged or start > merged[-1][1] + 1e-6:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    results = []

    recording_id = psg_path.name.split("-")[0]
    subject_id = recording_id[:5]

    for start, end in merged:

        if end - start < MIN_N3_DURATION:
            continue

        first = max(0, int(round(start * fs)))
        last = min(raw.n_times, int(round(end * fs)))

        eeg = raw.get_data(
            picks=[CHANNEL],
            start=first,
            stop=last
        )[0] * 1e6

        if len(eeg) < fs * MIN_N3_DURATION:
            continue

        filtered = sosfiltfilt(sos, eeg)

        troughs, _ = find_peaks(
            -filtered,
            distance=int(fs * 0.8)
        )

        for i in range(len(troughs) - 1):

            left = troughs[i]
            right = troughs[i + 1]

            period = (right - left) / fs

            if not 1.0 <= period <= 2.0:
                continue

            segment = filtered[left:right + 1]

            amplitude = (
                np.max(segment) - np.min(segment)
            ) / 2

            if amplitude <= 0:
                continue

            results.append({
                "subject_id": subject_id,
                "recording_id": recording_id,
                "event_time_s": first / fs + left / fs,
                "period_s": period,
                "frequency_hz": 1 / period,
                "amplitude_uv": amplitude
            })

    return results

# ==========================================
# 5. Process all recordings
# ==========================================

all_results = []
failed = []

for i, (psg, hyp) in enumerate(pairs, 1):

    print(f"[{i}/{len(pairs)}] {psg.name}")

    try:
        result = analyse_recording(psg, hyp)
        all_results.extend(result)

    except Exception as e:
        failed.append((psg.name, str(e)))
        print("ERROR:", e)

if not all_results:
    raise RuntimeError("No slow-wave candidates detected.")

df = pd.DataFrame(all_results)

df.to_csv(
    OUTPUT_DIR / "slow_wave_events.csv",
    index=False
)

# ==========================================
# 6. Event-level statistics
# ==========================================

frequency = df["frequency_hz"].to_numpy()
amplitude = df["amplitude_uv"].to_numpy()

def estimate_parameters(freq, amp):

    # Frequency parameters
    f0 = np.mean(freq)
    sigma_f = np.std(freq, ddof=1)

    # Amplitude parameters (linear mapping)
    A0 = np.mean(amp)
    sigma_A = np.std(amp, ddof=1) / A0

    return f0, sigma_f, A0, sigma_A

f0, sigma_f, A0, sigma_A = estimate_parameters(
    frequency, amplitude
)

print("\n=== EVENT-LEVEL STATISTICS ===")
print("Events:", len(df))
print("Subjects:", df["subject_id"].nunique())
print("Recordings:", df["recording_id"].nunique())

print(f"f0 = {f0:.4f} Hz")
print(f"sigma_f = {sigma_f:.4f} Hz")
print(f"A0 = {A0:.2f} µV")
print(f"sigma_A = {sigma_A:.4f}")

# ==========================================
# 7. Subject-level statistics
# ==========================================

subject_stats = df.groupby("subject_id").agg(
    n_events=("frequency_hz", "size"),
    mean_frequency=("frequency_hz", "mean"),
    std_frequency=("frequency_hz", "std"),
    median_frequency=("frequency_hz", "median"),
    mean_amplitude=("amplitude_uv", "mean"),
    std_amplitude=("amplitude_uv", "std"),
    median_amplitude=("amplitude_uv", "median")
).reset_index()

subject_stats.to_csv(
    OUTPUT_DIR / "subject_statistics.csv",
    index=False
)

print("\n=== SUBJECT-LEVEL SUMMARY ===")
print(subject_stats.describe().round(3))

# ==========================================
# 8. Distributions
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4)
)

axes[0].hist(
    frequency,
    bins=40,
    density=True,
    alpha=0.8
)
axes[0].axvline(
    f0,
    color="orange",
    linestyle="--",
    label=f"f0 = {f0:.3f} Hz"
)
axes[0].set_xlabel("Cycle frequency (Hz)")
axes[0].set_ylabel("Probability density")
axes[0].set_title("N3 Slow-Wave Frequency")
axes[0].legend()

axes[1].hist(
    amplitude,
    bins=40,
    density=True,
    alpha=0.8
)
axes[1].axvline(
    A0,
    color="orange",
    linestyle="--",
    label=f"A0 = {A0:.1f} µV"
)
axes[1].set_xlabel("Half peak-to-peak amplitude (µV)")
axes[1].set_ylabel("Probability density")
axes[1].set_title("N3 Slow-Wave Amplitude")
axes[1].legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "slow_wave_distributions.png",
    dpi=200
)

plt.show()

# ==========================================
# 9. Save parameters and failures
# ==========================================

np.savez(
    OUTPUT_DIR / "candidate_parameters.npz",
    f0=f0,
    sigma_f=sigma_f,
    A0=A0,
    sigma_A=sigma_A,
    frequency=frequency,
    amplitude=amplitude
)

pd.DataFrame(
    failed,
    columns=["recording", "error"]
).to_csv(
    OUTPUT_DIR / "failed_recordings.csv",
    index=False
)

print("\nAnalysis complete.")
print("Results saved to:", OUTPUT_DIR)
print("Failed recordings:", len(failed))
