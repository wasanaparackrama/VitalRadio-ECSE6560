from pathlib import Path
import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import (
    butter,
    sosfiltfilt,
    detrend,
    find_peaks
)


C = 299_792_458.0


def load_h5(path):

    with h5py.File(path, "r") as f:

        raw_flat = f["If"][:]
        time_s = f["Tim"][:]

        N = int(f["BrdCfg/N"][()])
        adc_fs = float(f["BrdCfg/fs"][()])
        f_start = float(f["BrdCfg/FreqStrt"][()])
        f_stop = float(f["BrdCfg/FreqStop"][()])
        t_ramp = float(f["BrdCfg/TimUp"][()])

    raw = raw_flat.reshape(
        raw_flat.shape[0],
        4,
        N
    )

    raw = np.transpose(
        raw,
        (0, 2, 1)
    )

    return (
        raw,
        time_s,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )


def range_fft(
    raw,
    adc_fs,
    f_start,
    f_stop,
    t_ramp,
    nfft=2048
):

    x = raw[:, 1:, :].astype(float)

    x -= np.mean(
        x,
        axis=1,
        keepdims=True
    )

    window = np.hanning(
        x.shape[1]
    )

    z = np.fft.rfft(
        x * window[None, :, None],
        n=nfft,
        axis=1
    )

    bandwidth = f_stop - f_start
    slope = bandwidth / t_ramp

    beat_frequency = np.fft.rfftfreq(
        nfft,
        d=1 / adc_fs
    )

    ranges = (
        C * beat_frequency
        / (2 * slope)
    )

    return ranges, z


def estimate_heart_rate(
    segment,
    fs,
    breathing_hz=None
):

    low = 0.8
    high = 2.5

    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    heart = sosfiltfilt(
        sos,
        segment
    )

    N = len(heart)

    window = np.hanning(N)

    spectrum = np.abs(
        np.fft.rfft(
            heart * window
        )
    )

    frequencies = np.fft.rfftfreq(
        N,
        d=1 / fs
    )

    valid = np.where(
        (frequencies >= low)
        &
        (frequencies <= high)
    )[0]

    local_spectrum = spectrum[valid]

    peaks, _ = find_peaks(
        local_spectrum
    )

    candidates = valid[peaks]

    if len(candidates) == 0:

        peak = valid[
            np.argmax(
                spectrum[valid]
            )
        ]

        return (
            frequencies[peak] * 60
        )

    # Strongest first
    candidates = sorted(
        candidates,
        key=lambda i: spectrum[i],
        reverse=True
    )

    # -----------------------------------
    # Reject breathing harmonics
    # -----------------------------------

    for candidate in candidates:

        f = frequencies[
            candidate
        ]

        reject = False

        if breathing_hz is not None:

            for harmonic in range(
                2,
                10
            ):

                harmonic_frequency = (
                    harmonic
                    * breathing_hz
                )

                if abs(
                    f - harmonic_frequency
                ) < 0.05:

                    reject = True
                    break

        if not reject:

            return f * 60

    # Fallback
    return (
        frequencies[
            candidates[0]
        ]
        * 60
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "file",
        type=Path
    )

    parser.add_argument(
        "--bin",
        type=int,
        required=True
    )

    parser.add_argument(
        "--rx",
        type=int,
        required=True
    )

    parser.add_argument(
        "--breathing-hz",
        type=float,
        default=None
    )

    args = parser.parse_args()

    (
        raw,
        time_s,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    ) = load_h5(args.file)

    ranges, fft_data = range_fft(
        raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )

    z = fft_data[
        :,
        args.bin,
        args.rx - 1
    ]

    phase = np.unwrap(
        np.angle(z)
    )

    phase = detrend(
        phase
    )

    # -----------------------------------
    # Real timestamps
    # -----------------------------------

    t_original = (
        time_s - time_s[0]
    )

    median_dt = np.median(
        np.diff(t_original)
    )

    fs = 1.0 / median_dt

    t_uniform = np.arange(
        0,
        t_original[-1],
        median_dt
    )

    phase_uniform = np.interp(
        t_uniform,
        t_original,
        phase
    )

    # -----------------------------------
    # Sliding windows
    #
    # 30-second window
    # 15-second overlap
    # -----------------------------------

    window_seconds = 30
    step_seconds = 15

    window_samples = int(
        window_seconds * fs
    )

    step_samples = int(
        step_seconds * fs
    )

    times = []
    rates = []

    for start in range(
        0,
        len(phase_uniform) - window_samples,
        step_samples
    ):

        stop = (
            start + window_samples
        )

        segment = phase_uniform[
            start:stop
        ]

        bpm = estimate_heart_rate(
            segment,
            fs,
            args.breathing_hz
        )

        center = (
            t_uniform[start]
            +
            t_uniform[stop - 1]
        ) / 2

        times.append(
            center
        )

        rates.append(
            bpm
        )

        print(
            f"{center:6.1f} s : "
            f"{bpm:6.1f} BPM"
        )

    rates = np.asarray(
        rates
    )

    print()
    print("==============================")
    print("HEART-RATE STABILITY")
    print("==============================")

    print(
        "Mean heart rate:",
        np.mean(rates),
        "BPM"
    )

    print(
        "Median heart rate:",
        np.median(rates),
        "BPM"
    )

    print(
        "Standard deviation:",
        np.std(rates),
        "BPM"
    )

    print("==============================")

    # -----------------------------------
    # Plot
    # -----------------------------------

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(
        times,
        rates,
        marker="o"
    )

    plt.axhline(
        np.median(rates),
        linestyle="--",
        label=(
            f"Median = "
            f"{np.median(rates):.1f} BPM"
        )
    )

    plt.xlabel(
        "Time (s)"
    )

    plt.ylabel(
        "Estimated heart rate (BPM)"
    )

    plt.title(
        "Heart-Rate Stability Over Time"
    )

    plt.ylim(
        45,
        150
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "1m_heart_stability.png",
        dpi=200
    )

    plt.show()


if __name__ == "__main__":
    main()