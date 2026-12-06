"""Analyze Vernier Graphical Analysis EKG/Heart Rate CSV exports.

Heart rate: mean of built-in sensor readings after the chosen warm-up.
Breathing rate: exploratory ECG-derived respiration (EDR), not ground truth.
Optional manual breath count: independent reference for the full recording.
"""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks, periodogram


def load_recording(csv_path, dataset=None):
    """Read one Vernier run, never combine columns from different runs."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    runs = {}
    for col in df.columns:
        match = re.match(r"\s*Data\s+Set\s+(\d+)\s*:\s*(.*)", col, re.I)
        if match:
            runs.setdefault(int(match[1]), {})[match[2].lower()] = col

    def populated(columns, prefix):
        return [c for name, c in columns.items() if name.startswith(prefix)
                and pd.to_numeric(df[c], errors="coerce").notna().any()]

    usable = [n for n, cols in runs.items()
              if populated(cols, "time") and populated(cols, "ekg")]
    if not usable:
        raise ValueError("No populated Vernier time/EKG dataset found.")
    n = max(usable) if dataset is None else dataset
    if n not in usable:
        raise ValueError(f"Dataset {n} not usable; available: {usable}")
    cols = runs[n]
    time_col = populated(cols, "time")[0]
    ekg_cols = populated(cols, "ekg")
    if len(ekg_cols) != 1:
        raise ValueError("Multiple populated EKG channels; choose one in the export.")
    hr_cols = populated(cols, "heart rate")
    def numeric(c):
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
    t = numeric(time_col)
    x = numeric(ekg_cols[0])
    hr = numeric(hr_cols[0]) if hr_cols else np.full(len(t), np.nan)
    return n, t, x, hr


def dominant_respiration(times, values):
    """Interpolate beat-level features, then find dominant 0.1–0.5 Hz peak."""
    if len(times) < 15 or times[-1] - times[0] < 30:
        return np.nan
    fs = 4.0
    grid = np.arange(times[0], times[-1], 1 / fs)
    v = np.interp(grid, times, values)
    f, power = periodogram(v, fs=fs, window="hann", detrend="linear",
                           nfft=max(4096, len(v)))
    band = (f >= 0.1) & (f <= 0.5)
    if not np.any(band) or np.max(power[band]) <= 0:
        return np.nan
    return float(f[band][np.argmax(power[band])])


def analyze(csv_path, dataset=None, skip_seconds=6.0, breaths=None):
    n, t_all, x_all, hr_all = load_recording(csv_path, dataset)
    mask = np.isfinite(t_all) & np.isfinite(x_all)
    t, x = t_all[mask], x_all[mask]
    if len(t) < 100:
        raise ValueError("Too few EKG samples.")
    t0 = t[0]
    t = t - t0
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("Time must increase strictly.")
    fs = 1 / np.median(dt)
    if not np.allclose(dt, 1 / fs, rtol=0.05, atol=1e-6):
        raise ValueError("Irregular sampling or missing EKG samples; review export.")
    if fs <= 80:
        raise ValueError("Sampling rate too low for 40 Hz filter.")
    duration = t[-1]
    if skip_seconds < 0 or skip_seconds >= duration:
        raise ValueError("Warm-up must be shorter than recording duration.")

    # 1. Use the built-in heart-rate output. Blank cells are expected.
    hr_mask = (np.isfinite(t_all) & np.isfinite(hr_all)
               & (t_all - t0 >= skip_seconds - 1e-8)
               & (t_all - t0 <= duration + 1e-8))
    readings = hr_all[hr_mask]
    positive = readings[readings > 0]
    sensor_hr = float(np.mean(positive)) if len(positive) else np.nan

    # 2. Offline R-peak detection is a quality cross-check, not a new sensor.
    filtered = sosfiltfilt(butter(4, [0.5, 40], btype="bandpass", fs=fs,
                                   output="sos"), x)
    # These thresholds are tuned to the positive R peaks in the supplied files.
    peaks, _ = find_peaks(filtered, distance=max(1, int(0.35 * fs)),
                          prominence=0.20, height=0.12)
    peak_t = t[peaks]
    after = peak_t[peak_t >= skip_seconds]
    peak_hr = float(60 / np.mean(np.diff(after))) if len(after) >= 2 else np.nan
    warnings = []
    if len(readings) == 0:
        warnings.append("No built-in HR readings in analysis interval")
    if len(positive) < len(readings):
        warnings.append("Nonpositive HR readings; inspect signal")
    if np.isfinite(sensor_hr) and np.isfinite(peak_hr):
        if abs(sensor_hr - peak_hr) > 5:
            warnings.append("HR methods differ by >5 BPM; inspect signal")
    else:
        warnings.append("HR cross-check unavailable")
    # Do not silently treat questionable sensor averages as ground truth.
    reference_hr = sensor_hr if not warnings else np.nan

    # 3. Exploratory EDR from R-peak amplitude and RR interval variations.
    # Use the full recording for EDR to retain frequency resolution.
    f_amp = dominant_respiration(peak_t, filtered[peaks])
    rr = np.diff(peak_t)
    f_rr = dominant_respiration((peak_t[:-1] + peak_t[1:]) / 2, rr)
    if not np.isfinite(f_amp) or not np.isfinite(f_rr):
        edr_status = "Insufficient data; use 60-second recording"
    elif abs(f_amp - f_rr) > 0.05:
        edr_status = "Methods disagree; low confidence"
    else:
        edr_status = "Methods agree; still unvalidated"
    # Optional independent reference: count breaths over full EKG duration.
    measured_br = 60 * breaths / duration if breaths is not None else np.nan
    return {
        "file": str(csv_path), "dataset": n, "duration_s": duration,
        "sampling_hz": fs, "ekg_samples": len(t), "hr_start_s": skip_seconds,
        "hr_readings": len(readings), "hr_valid_positive_readings": len(positive),
        "sensor_hr_mean_bpm": sensor_hr, "r_peak_hr_bpm": peak_hr,
        "hr_reference_candidate_bpm": reference_hr,
        "hr_reference_candidate_hz": reference_hr / 60,
        "hr_quality": "; ".join(warnings) or "Cross-check agrees; confirm waveform",
        "edr_amplitude_bpm": 60 * f_amp, "edr_amplitude_hz": f_amp,
        "edr_rr_bpm": 60 * f_rr, "edr_quality": edr_status,
        "breath_reference_bpm": measured_br, "breath_reference_hz": measured_br / 60,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Vernier CSV file or folder of CSVs")
    parser.add_argument("--dataset", type=int, help="Data Set number (default: latest)")
    parser.add_argument("--skip-seconds", type=float, default=6.0,
                        help="Initial seconds excluded from HR averaging (default: 6)")
    parser.add_argument("--breaths", type=int, help="Manual breath count over full recording (one CSV only)")
    parser.add_argument("--output", type=Path, help="Optional summary CSV path")
    args = parser.parse_args()
    paths = sorted(args.path.rglob("*.csv")) if args.path.is_dir() else [args.path]
    if args.output:
        paths = [p for p in paths if p.resolve() != args.output.resolve()]
    if not paths:
        parser.error("No CSV files found")
    if args.breaths is not None and (len(paths) != 1 or args.breaths < 0):
        parser.error("--breaths requires one CSV and a nonnegative count")
    rows = []
    for path in paths:
        try:
            result = analyze(path, args.dataset, args.skip_seconds, args.breaths)
            rows.append(result)
            print(f"\n{path} | Data Set {result['dataset']} | {result['duration_s']:.2f} s")
            print(f"Sensor HR: {result['sensor_hr_mean_bpm']:.2f} BPM")
            print(f"R-peak HR cross-check: {result['r_peak_hr_bpm']:.2f} BPM")
            print(f"HR reference candidate: {result['hr_reference_candidate_bpm']:.2f} BPM")
            print(f"HR quality: {result['hr_quality']}")
            print(f"EDR breathing estimate (amplitude): {result['edr_amplitude_bpm']:.2f} breaths/min")
            print(f"EDR breathing estimate (RR): {result['edr_rr_bpm']:.2f} breaths/min")
            print(f"EDR quality: {result['edr_quality']}")
            print(f"Independent breathing reference: {result['breath_reference_bpm']:.2f} breaths/min")
        except (ValueError, OSError) as exc:
            print(f"Skipped {path}: {exc}")
    if args.output and rows:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.6f", na_rep="")
        print(f"\nSaved {args.output}")
    if not rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
