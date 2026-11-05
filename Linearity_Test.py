"""
linearity_analysis.py  --  Step 3: linearity and saturation of an
energy-integrating X-ray scintillator + CCD detector.

Idea of the measurement
-----------------------
The pixel signal is proportional to the total X-ray energy deposited.
If we double the exposure (tube current x time), the deposited energy
doubles, so the signal (after bias subtraction) should double too.
Deviations from this straight line tell us about the detector (or about
an unstable tube, see the warnings at the end of the script).

Input data
----------
For every exposure setting we need a stack of frames:
    frames.shape == (n_frames, y, x), in ADU
plus the master bias frame and the bad-pixel mask from step 1.
Only the two load_* functions below need to be adapted to your files.
"""

import numpy as np
import matplotlib.pyplot as plt


# =====================================================================
# SETTINGS  (change these to match your experiment)
# =====================================================================
# Uniform region of interest (ROI). Choose an area that is evenly
# illuminated, away from the edges (edges have lower flux and blooming).
ROI_Y = slice(100, 300)
ROI_X = slice(100, 300)

# Maximum value the ADC can output. 16 bit -> 65535, 14 bit -> 16383.
# Needed to tell ADC clipping apart from real detector saturation.
ADC_MAX = 2**16 - 1

# The linear fit starts with the N lowest-signal points.
N_START_POINTS = 5

# A point counts as "non-linear" if it lies more than this far (in %)
# from the extrapolated straight line.
LINEAR_TOLERANCE_PERCENT = 1.0

# Saturation onset: the local slope (signal gained per unit exposure)
# has dropped below this fraction of the low-signal slope.
SATURATION_SLOPE_FRACTION = 0.10

EXPOSURE_LABEL = "Exposure (e.g. mAs)"


# =====================================================================
# DATA LOADING  (adapt these two functions to your real files)
# =====================================================================
def load_exposure_series():
    """
    Must return:
        exposure_values : 1D array, one number per exposure setting
        frame_stacks    : list of 3D arrays (n_frames, y, x) in ADU,
                          one array per exposure setting, same order
    """
    raise NotImplementedError(
        "Write the loading code for your exposure series here."
    )


def load_bias_and_mask():
    """
    Must return:
        master_bias    : 2D array (y, x), offset per pixel in ADU (step 1)
        bad_pixel_mask : 2D bool array (y, x), True = hot/noisy pixel
    """
    raise NotImplementedError(
        "Load the master bias and the bad-pixel mask from step 1 here."
    )


# =====================================================================
# ANALYSIS FUNCTIONS
# =====================================================================
def roi_mean_per_frame(frames, master_bias, bad_pixel_mask):
    """
    Mean signal in the ROI for every frame, in ADU above the bias.

    Physics: raw ADU = bias offset + signal. The offset is not caused by
    X-rays, so it must be removed first; otherwise the straight line
    would not pass through zero and the percentage deviations would be
    wrong, especially at low signal.
    """
    # Cut out the ROI from the frames, the bias and the mask.
    roi_frames = frames[:, ROI_Y, ROI_X].astype(float)
    roi_bias = master_bias[ROI_Y, ROI_X]
    roi_good = ~bad_pixel_mask[ROI_Y, ROI_X]        # True = usable pixel

    # Subtract the bias pixel by pixel (this also removes fixed pattern).
    roi_signal = roi_frames - roi_bias

    # Keep only good pixels, then average over them for each frame.
    return roi_signal[:, roi_good].mean(axis=1)


def fraction_at_adc_limit(frames):
    """Fraction of ROI pixels sitting at the ADC maximum (raw data)."""
    return float(np.mean(frames[:, ROI_Y, ROI_X] >= ADC_MAX))


def percent_deviation(measured, predicted):
    """Deviation from the straight line in % of the predicted value."""
    return 100.0 * (measured - predicted) / predicted


def find_linear_range(exposure, signal, start_points, tolerance_percent):
    """
    Grow the fit range point by point.

    1. Fit a line to the lowest n points (n = start_points at first).
    2. Predict the next two points with this line.
    3. If BOTH are further than the tolerance from the prediction, the
       response has started to bend: stop. (Requiring two points avoids
       stopping because of a single noisy point.)
    4. Otherwise add the next point and repeat.

    Returns the number of points that belong to the linear range.
    """
    n_points = len(exposure)
    n_used = start_points

    while n_used < n_points:
        slope, intercept = np.polyfit(exposure[:n_used], signal[:n_used], 1)

        # Look at the next (up to) two points beyond the current range.
        ahead = range(n_used, min(n_used + 2, n_points))
        deviations = [
            percent_deviation(signal[i], slope * exposure[i] + intercept)
            for i in ahead
        ]

        if all(abs(d) > tolerance_percent for d in deviations):
            break
        n_used += 1

    return n_used


def find_saturation(exposure, signal, linear_slope, n_linear, slope_fraction):
    """
    Saturation onset = first place beyond the linear range where the
    local slope d(signal)/d(exposure) falls below a fraction of the
    low-signal slope. Returns (index, signal level) or (None, None).

    Physics: near full-well capacity extra charge can no longer be
    stored (it spills into neighbours or is lost), so adding more
    X-rays adds less and less signal: the curve flattens.
    """
    for i in range(max(n_linear - 1, 0), len(exposure) - 1):
        local_slope = (signal[i + 1] - signal[i]) / (exposure[i + 1] - exposure[i])
        if local_slope < slope_fraction * linear_slope:
            return i, signal[i]
    return None, None


# =====================================================================
# MAIN PROGRAM
# =====================================================================
def main():
    # ---- 1. Load data -------------------------------------------------
    exposure_values, frame_stacks = load_exposure_series()
    master_bias, bad_pixel_mask = load_bias_and_mask()

    exposure_values = np.asarray(exposure_values, dtype=float)
    order = np.argsort(exposure_values)             # sort low -> high
    exposure_values = exposure_values[order]
    frame_stacks = [frame_stacks[i] for i in order]
    n_levels = len(exposure_values)

    # ---- 2. Mean signal per exposure level ----------------------------
    mean_signal = np.zeros(n_levels)       # ADU above bias
    sem_signal = np.zeros(n_levels)        # statistical error of the mean
    scatter_percent = np.zeros(n_levels)   # frame-to-frame scatter in %
    clipped_fraction = np.zeros(n_levels)  # fraction of pixels at ADC max

    for i, frames in enumerate(frame_stacks):
        frame_means = roi_mean_per_frame(frames, master_bias, bad_pixel_mask)
        mean_signal[i] = frame_means.mean()
        if len(frame_means) > 1:
            std = frame_means.std(ddof=1)
            sem_signal[i] = std / np.sqrt(len(frame_means))
            scatter_percent[i] = 100.0 * std / mean_signal[i]
        else:
            sem_signal[i] = np.nan
            scatter_percent[i] = np.nan
        clipped_fraction[i] = fraction_at_adc_limit(frames)

    # ---- 3. Straight-line fit in the low-signal range -----------------
    n_linear = find_linear_range(
        exposure_values, mean_signal, N_START_POINTS, LINEAR_TOLERANCE_PERCENT
    )
    slope, intercept = np.polyfit(
        exposure_values[:n_linear], mean_signal[:n_linear], 1
    )
    fitted_line = slope * exposure_values + intercept   # extrapolated to all points
    deviation_percent = percent_deviation(mean_signal, fitted_line)

    # Where the fitted line crosses zero signal (on the exposure axis).
    x_intercept = -intercept / slope

    # ---- 4. Saturation ------------------------------------------------
    sat_index, sat_level = find_saturation(
        exposure_values, mean_signal, slope, n_linear, SATURATION_SLOPE_FRACTION
    )

    # ---- 5. Report ----------------------------------------------------
    print("=== Linearity result ===")
    print(f"Points in linear range : {n_linear} of {n_levels}")
    print(f"Linear range up to     : {mean_signal[n_linear - 1]:.1f} ADU "
          f"(exposure {exposure_values[n_linear - 1]:g})")
    print(f"Slope (sensitivity)    : {slope:.4g} ADU per exposure unit")
    print(f"Intercept              : {intercept:.2f} ADU")
    print(f"Zero-signal exposure   : {x_intercept:.4g} exposure units")
    rms_dev = np.sqrt(np.mean(deviation_percent[:n_linear] ** 2))
    print(f"RMS deviation in range : {rms_dev:.3f} %")
    print(f"Max |deviation| in range: "
          f"{np.max(np.abs(deviation_percent[:n_linear])):.3f} %")

    print("\n=== Saturation ===")
    if sat_index is None:
        print("No flattening found: saturation was NOT reached in this series.")
    else:
        print(f"Response flattens at   : {sat_level:.1f} ADU "
              f"(exposure {exposure_values[sat_index]:g})")
    print(f"Highest measured signal: {mean_signal.max():.1f} ADU")
    max_raw = mean_signal.max() + master_bias[ROI_Y, ROI_X].mean()
    print(f"Highest raw level      : {max_raw:.1f} ADU "
          f"(ADC maximum = {ADC_MAX})")
    if clipped_fraction.max() > 0:
        print(f"WARNING: up to {100 * clipped_fraction.max():.2f} % of ROI "
              "pixels sit at the ADC limit. That is ADC clipping, not "
              "detector saturation.")

    print("\n=== Warnings ===")
    if np.nanmax(scatter_percent) > 1.0:
        print("Frame-to-frame scatter of the ROI mean exceeds 1 %. "
              "This mixes tube instability with detector behaviour. "
              "Check the tube output before trusting small deviations.")
    if abs(x_intercept) > 0.05 * exposure_values[n_linear - 1]:
        print("The line does not pass near zero exposure. Possible causes: "
              "wrong bias subtraction, X-ray timing offset (shutter/tube "
              "ramp-up), or scattered light/dark current.")

    # ---- 6. Plots -----------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(7, 10), sharex=True)

    # (a) signal vs exposure
    ax = axes[0]
    ax.errorbar(exposure_values, mean_signal, yerr=sem_signal, fmt="o",
                label="measured")
    ax.plot(exposure_values, fitted_line, "-", label="linear fit (extrapolated)")
    ax.axvline(exposure_values[n_linear - 1], color="gray", ls=":",
               label="end of fit range")
    if sat_index is not None:
        ax.axhline(sat_level, color="red", ls="--", label="saturation onset")
    ax.set_ylabel("Mean signal above bias (ADU)")
    ax.legend()
    ax.set_title("Response of the detector")

    # (b) deviation from linearity
    ax = axes[1]
    ax.plot(exposure_values, deviation_percent, "o-")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhspan(-LINEAR_TOLERANCE_PERCENT, LINEAR_TOLERANCE_PERCENT,
               color="green", alpha=0.15, label="tolerance band")
    ax.set_ylabel("Deviation from line (%)")
    ax.legend()

    # (c) frame-to-frame scatter
    ax = axes[2]
    ax.plot(exposure_values, scatter_percent, "o-")
    ax.set_ylabel("Frame-to-frame scatter (%)")
    ax.set_xlabel(EXPOSURE_LABEL)

    fig.tight_layout()
    plt.savefig("linearity_result.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()