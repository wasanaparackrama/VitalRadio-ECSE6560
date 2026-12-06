from pathlib import Path
import argparse

import h5py
import numpy as np


C = 299_792_458.0


def load_h5(path):

    with h5py.File(path, "r") as f:

        raw_flat = f["If"][:]

        N = int(f["BrdCfg/N"][()])
        adc_fs = float(f["BrdCfg/fs"][()])
        f_start = float(f["BrdCfg/FreqStrt"][()])
        f_stop = float(f["BrdCfg/FreqStop"][()])
        t_ramp = float(f["BrdCfg/TimUp"][()])

    # -------------------------------------------------
    # Convert saved TinyRad format:
    #
    # (frames, 1024)
    #
    # to:
    #
    # (frames, 256, 4)
    # -------------------------------------------------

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

    # -------------------------------------------------
    # Remove TinyRad frame-counter sample
    # -------------------------------------------------

    x = raw[:, 1:, :].astype(float)

    # -------------------------------------------------
    # Remove DC component independently
    # for each frame and RX channel
    # -------------------------------------------------

    x -= np.mean(
        x,
        axis=1,
        keepdims=True
    )

    # -------------------------------------------------
    # Apply Hanning window
    # -------------------------------------------------

    window = np.hanning(
        x.shape[1]
    )

    # -------------------------------------------------
    # Complex range FFT
    #
    # IMPORTANT:
    # Keep the COMPLEX FFT values because we need
    # phase later for breathing / heart-rate analysis.
    # -------------------------------------------------

    z = np.fft.rfft(
        x * window[None, :, None],
        n=nfft,
        axis=1
    )

    # -------------------------------------------------
    # FMCW range calculation
    # -------------------------------------------------

    bandwidth = (
        f_stop - f_start
    )

    slope = (
        bandwidth / t_ramp
    )

    beat_frequency = np.fft.rfftfreq(
        nfft,
        d=1 / adc_fs
    )

    ranges = (
        C * beat_frequency
        / (2 * slope)
    )

    return ranges, z


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Select the strongest human-related "
            "TinyRad range bin and RX channel."
        )
    )

    # -------------------------------------------------
    # Input files
    # -------------------------------------------------

    parser.add_argument(
        "empty",
        type=Path,
        help="Empty-room TinyRad H5 recording"
    )

    parser.add_argument(
        "person",
        type=Path,
        help="TinyRad H5 recording containing a person"
    )

    # -------------------------------------------------
    # Configurable target search range
    # -------------------------------------------------

    parser.add_argument(
        "--range-min",
        type=float,
        default=0.5,
        help="Minimum range to search in meters"
    )

    parser.add_argument(
        "--range-max",
        type=float,
        default=2.0,
        help="Maximum range to search in meters"
    )

    args = parser.parse_args()

    # -------------------------------------------------
    # Validate range arguments
    # -------------------------------------------------

    if args.range_min < 0:
        parser.error(
            "--range-min must be >= 0"
        )

    if args.range_max <= args.range_min:
        parser.error(
            "--range-max must be greater than --range-min"
        )

    # -------------------------------------------------
    # Load empty-room recording
    # -------------------------------------------------

    (
        empty_raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    ) = load_h5(args.empty)

    # -------------------------------------------------
    # Load person recording
    # -------------------------------------------------

    (
        person_raw,
        person_adc_fs,
        person_f_start,
        person_f_stop,
        person_t_ramp
    ) = load_h5(args.person)

    # -------------------------------------------------
    # Make sure both recordings use the
    # same radar configuration
    # -------------------------------------------------

    if not np.isclose(
        adc_fs,
        person_adc_fs
    ):
        raise ValueError(
            "ADC sampling rates do not match."
        )

    if not np.isclose(
        f_start,
        person_f_start
    ):
        raise ValueError(
            "Start frequencies do not match."
        )

    if not np.isclose(
        f_stop,
        person_f_stop
    ):
        raise ValueError(
            "Stop frequencies do not match."
        )

    if not np.isclose(
        t_ramp,
        person_t_ramp
    ):
        raise ValueError(
            "Chirp durations do not match."
        )

    # -------------------------------------------------
    # Complex range FFT
    # -------------------------------------------------

    ranges, empty_fft = range_fft(
        empty_raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )

    _, person_fft = range_fft(
        person_raw,
        adc_fs,
        f_start,
        f_stop,
        t_ramp
    )

    # -------------------------------------------------
    # Calculate mean power PER RX CHANNEL
    #
    # Shape:
    # range bins x 4 RX channels
    # -------------------------------------------------

    empty_power = np.mean(
        np.abs(empty_fft) ** 2,
        axis=0
    )

    person_power = np.mean(
        np.abs(person_fft) ** 2,
        axis=0
    )

    eps = 1e-20

    empty_db = (
        10
        * np.log10(
            empty_power + eps
        )
    )

    person_db = (
        10
        * np.log10(
            person_power + eps
        )
    )

    # -------------------------------------------------
    # Difference between person and empty room
    #
    # Positive value means stronger response
    # when the person is present.
    # -------------------------------------------------

    difference_db = (
        person_db
        - empty_db
    )

    # -------------------------------------------------
    # Search only inside user-specified range
    # -------------------------------------------------

    search = (
        (ranges >= args.range_min)
        &
        (ranges <= args.range_max)
    )

    indices = np.where(
        search
    )[0]

    if len(indices) == 0:
        raise ValueError(
            "No FFT bins found inside the "
            "selected range window."
        )

    # -------------------------------------------------
    # Find best combination:
    #
    # target range bin + RX channel
    # -------------------------------------------------

    search_difference = (
        difference_db[
            indices,
            :
        ]
    )

    flat_index = np.argmax(
        search_difference
    )

    local_bin, rx = np.unravel_index(
        flat_index,
        search_difference.shape
    )

    target_bin = indices[
        local_bin
    ]

    target_range = ranges[
        target_bin
    ]

    increase = difference_db[
        target_bin,
        rx
    ]

    # -------------------------------------------------
    # Print results
    # -------------------------------------------------

    print()
    print("==============================")
    print("TARGET SELECTION RESULT")
    print("==============================")

    print(
        "Search range:",
        args.range_min,
        "to",
        args.range_max,
        "m"
    )

    print(
        "Target FFT bin:",
        target_bin
    )

    print(
        "Target range:",
        target_range,
        "m"
    )

    print(
        "Selected RX channel:",
        rx + 1
    )

    print(
        "Human increase:",
        increase,
        "dB"
    )

    print()
    print(
        "Difference at target range:"
    )

    for ch in range(4):

        print(
            f"RX{ch + 1}:",
            f"{difference_db[target_bin, ch]:.2f}",
            "dB"
        )

    print()
    print("==============================")


if __name__ == "__main__":
    main()