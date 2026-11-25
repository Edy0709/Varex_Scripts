"""
Step 1: dark / bias frame analysis for an X-ray scintillator + CCD detector.

Input : a 3D NumPy array with axes (frame, y, x), in ADU (digital counts).
        These are frames taken with ZERO X-ray exposure (bias frames).
        If you also have dark frames (long exposure, no X-rays), run the
        same script on them and compare the mean offset: the difference
        is the dark current accumulated during the exposure time.

What we measure, and why:
  1. Offset (bias level)  : the baseline the electronics add to every pixel.
  2. Read noise           : random variation from frame to frame (temporal noise).
  3. Fixed-pattern noise  : pixel-to-pixel offset differences that stay the same
                            in every frame (so they can be subtracted).
  4. Bad pixels           : hot pixels (high offset) and noisy pixels.
  5. Stability            : does the mean level drift during the measurement?
  6. Row/column structure : typical CCD readout pattern.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import sys
sys.path.append(r'C:\XRD_API\API\xrd_api_v0_1\xrd_api_v0_1')
from xrd_api import read_his


# ----------------------------------------------------------------------
# Settings you may want to change
# ----------------------------------------------------------------------
BIAS_FILE = [r"C:\Edy\12_11_2026_Dark\Dark_Gain3_30fm_TermaliStabel.his", r"C:\Edy\12_11_2026_Dark\Dark_Gain3_30fm_TermaliStabel_2.his", r"C:\Edy\12_11_2026_Dark\Dark_Gain3_30fm_TermaliStabel_3.his", r"C:\Edy\12_11_2026_Dark\Dark_Gain3_30fm_TermaliStabel_4.his"]   # path to your data (see load_frames below)
BIAS_FILE = [r"C:\Edy\23_11_2026_Dark\30_Dark_Frames_Gain3.his", r"C:\Edy\23_11_2026_Dark\30_Dark_Frames_Gain3_2.his", r"C:\Edy\23_11_2026_Dark\30_Dark_Frames_Gain3_3.his"]   # path to your data (see load_frames below)
BIAS_FILE = [r"C:\Edy\10_11_2026_Dark_Long_Exposer\Dark_Gain7_10fm.his"]   # path to your data (see load_frames below)

HOT_SIGMA = 5.0                 # a pixel is "bad" if it is more than this many
                                # sigma away from the typical pixel


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def load_frames(path):
    """Load the frames as a 3D array with axes (frame, y, x).

    Here we assume a .npy file. When you know your real data format,
    only this function has to change (e.g. read FITS or TIFF files and
    stack them with np.stack). Everything else works on the 3D array.
    """
    if isinstance(path, list):
        paths = path
    else:
        paths = [path]

    frames_list = []
    for p in paths:
        frames = read_his(p)[0]

        # Validate each individual array
        if frames.ndim != 3:
            raise ValueError(f"Expected 3D array (frame, y, x), got shape {frames.shape}")

        frames_list.append(frames)

    # Stack all arrays along the frame axis (axis=0)
    frames_total = np.vstack(frames_list)



    if frames.ndim != 3:
        raise ValueError(f"Expected 3D array (frame, y, x), got shape {frames.shape}")
    if frames.shape[0] < 2:
        raise ValueError("Need at least 2 frames to measure temporal noise")
    return frames_total


# ----------------------------------------------------------------------
# Small helper
# ----------------------------------------------------------------------
def robust_sigma(values):
    """Standard deviation estimated with the median absolute deviation (MAD).

    Physics reason: a few hot pixels have huge values and would inflate a
    normal standard deviation. The MAD ignores them, so it describes the
    'typical' pixel. scale='normal' makes it equal to the usual sigma
    for a Gaussian distribution.
    """
    return stats.median_abs_deviation(values, axis=None, scale="normal")


# ----------------------------------------------------------------------
# Analysis steps
# ----------------------------------------------------------------------
def master_bias_and_temporal_std(frames):
    """Average over frames (axis 0) for every pixel separately.

    master_bias  : mean value of each pixel = its offset. Random noise is
                   reduced by sqrt(N_frames), so this is a clean map of the
                   fixed offset of each pixel.
    temporal_std : standard deviation of each pixel over time = the random
                   noise of that pixel (read noise, plus dark-current shot
                   noise if these are dark frames).
    """
    master_bias = frames.mean(axis=0, dtype=np.float64)
    temporal_std = frames.std(axis=0, ddof=1, dtype=np.float64)
    return master_bias, temporal_std


def read_noise_from_frame_differences(frames):
    """Second, independent estimate of the read noise.

    Subtract two consecutive frames. The fixed offset of each pixel is
    identical in both frames, so it cancels. Only random noise is left, and
    it appears twice (variance adds), so we divide by sqrt(2).
    This estimate is not affected by fixed-pattern noise.
    """
    sigma_per_pair = []
    for i in range(frames.shape[0] - 1):
        difference = frames[i + 1].astype(np.float64) - frames[i].astype(np.float64)
        sigma_per_pair.append(robust_sigma(difference) / np.sqrt(2))
    return np.median(sigma_per_pair)


def find_bad_pixels(master_bias, temporal_std, n_sigma=HOT_SIGMA):
    """Mark hot pixels (offset too high or too low) and noisy pixels."""
    # Hot / cold pixels: offset far from the typical offset.
    typical_offset = np.median(master_bias)
    offset_sigma = robust_sigma(master_bias)
    hot_mask = np.abs(master_bias - typical_offset) > n_sigma * offset_sigma

    # Noisy pixels: temporal noise far above the typical noise.
    typical_noise = np.median(temporal_std)
    noise_sigma = robust_sigma(temporal_std)
    noisy_mask = temporal_std > typical_noise + n_sigma * noise_sigma
    return hot_mask, noisy_mask


def frame_mean_drift(frames):
    """Mean of each whole frame as a function of frame number.

    If the electronics are stable, the frame means scatter only a little
    (read_noise / sqrt(number of pixels)). A trend means the offset drifts,
    for example because the detector is warming up.
    """
    frame_means = frames.mean(axis=(1, 2), dtype=np.float64)
    frame_number = np.arange(len(frame_means))
    slope, intercept = np.polyfit(frame_number, frame_means, 1)  # ADU per frame
    return frame_means, slope


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def make_plots(master_bias, temporal_std, frame_means, hot_mask, noisy_mask,
               read_noise, filename="bias_analysis.png"):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # 1) Offset map: fixed pattern and hot pixels are visible as structure.
    typical = np.median(master_bias)
    spread = robust_sigma(master_bias)
    image = axes[0, 0].imshow(master_bias, cmap="viridis",
                              vmin=typical - 5 * spread, vmax=typical + 5 * spread)
    axes[0, 0].set_title("Master bias (mean over frames)")
    axes[0, 0].set_xlabel("x [pixel]")
    axes[0, 0].set_ylabel("y [pixel]")
    fig.colorbar(image, ax=axes[0, 0], label="ADU")

    # 2) Histogram of offsets (log scale shows the hot-pixel tail).
    axes[0, 1].hist(master_bias.ravel(), bins=200, log=True)
    axes[0, 1].set_title("Offset distribution")
    axes[0, 1].set_xlabel("pixel offset [ADU]")
    axes[0, 1].set_ylabel("number of pixels")

    # 3) Histogram of temporal noise per pixel.
    axes[0, 2].hist(temporal_std.ravel(), bins=200, log=True)
    axes[0, 2].axvline(read_noise, color="red", label=f"median = {read_noise:.2f} ADU")
    axes[0, 2].set_title("Temporal noise per pixel")
    axes[0, 2].set_xlabel("standard deviation over frames [ADU]")
    axes[0, 2].set_ylabel("number of pixels")
    axes[0, 2].legend()

    # 4) Drift: mean of each frame versus frame number.
    axes[1, 0].plot(frame_means, "o-")
    axes[1, 0].set_title("Frame mean vs frame number")
    axes[1, 0].set_xlabel("frame number")
    axes[1, 0].set_ylabel("mean of frame [ADU]")

    # 5) Row and column profiles: CCD readout structure.
    axes[1, 1].plot(master_bias.mean(axis=1), label="mean over x (profile along y)")
    axes[1, 1].plot(master_bias.mean(axis=0), label="mean over y (profile along x)")
    axes[1, 1].set_title("Row / column profiles")
    axes[1, 1].set_xlabel("pixel index")
    axes[1, 1].set_ylabel("mean offset [ADU]")
    axes[1, 1].legend()

    # 6) Where are the bad pixels?
    bad_map = hot_mask.astype(int) + 2 * noisy_mask.astype(int)  # 1 hot, 2 noisy, 3 both
    axes[1, 2].imshow(bad_map, cmap="gray_r", interpolation="nearest")
    axes[1, 2].set_title("Bad pixels (hot or noisy)")
    axes[1, 2].set_xlabel("x [pixel]")
    axes[1, 2].set_ylabel("y [pixel]")

    fig.tight_layout()
    fig.savefig(filename, dpi=120)
    plt.show()


# ----------------------------------------------------------------------
# Main program: run the steps in order and explain each number
# ----------------------------------------------------------------------
def main():
    frames = load_frames(BIAS_FILE)
    n_frames, ny, nx = frames.shape
    print(f"Loaded {n_frames} frames of {ny} x {nx} pixels, dtype {frames.dtype}")

    # Saturation check on the raw data: a bias frame should be far from full scale.
    print(f"Raw value range: {frames.min()} to {frames.max()} ADU")

    master_bias, temporal_std = master_bias_and_temporal_std(frames)

    # Check the max and min of the offset image(the bias frame)
    print(f"Bias frame value range: {master_bias.min()} to {master_bias.max()} ADU")

    # --- 1. Offset -----------------------------------------------------
    offset = np.median(master_bias)
    print(f"\n1. Offset (median of master bias): {offset:.2f} ADU")
    print("   This is the baseline of the electronics. It must be subtracted")
    print("   from every X-ray image before any signal analysis.")

    # --- 2. Read noise -------------------------------------------------
    read_noise = np.median(temporal_std)
    read_noise_diff = read_noise_from_frame_differences(frames)
    print(f"\n2. Read noise: {read_noise:.2f} ADU (per-pixel std over frames, median)")
    print(f"   Cross-check from frame differences: {read_noise_diff:.2f} ADU")
    print("   This is the random noise floor for zero signal. A signal smaller than")
    print("   this is not detectable in a single pixel of a single frame.")
    print("   The two values should agree; if not, the noise is not simply")
    print("   independent from frame to frame.")

    # --- 3. Fixed-pattern noise ---------------------------------------
    # The spread of master_bias over pixels contains the true fixed pattern
    # AND leftover random noise: read_noise^2 / N_frames. Remove the latter.
    spatial_sigma = robust_sigma(master_bias)
    fixed_pattern_variance = spatial_sigma**2 - read_noise**2 / n_frames
    fixed_pattern_noise = np.sqrt(max(fixed_pattern_variance, 0.0))
    print(f"\n3. Fixed-pattern noise: {fixed_pattern_noise:.2f} ADU")
    print("   Pixel-to-pixel offset differences that are the same in every frame.")
    print("   Unlike read noise, this can be removed by subtracting the master bias.")

    # --- 4. Bad pixels -------------------------------------------------
    hot_mask, noisy_mask = find_bad_pixels(master_bias, temporal_std)
    print(f"\n4. Hot/cold pixels: {hot_mask.sum()} ({100 * hot_mask.mean():.3f} %)")
    print(f"   Noisy pixels:    {noisy_mask.sum()} ({100 * noisy_mask.mean():.3f} %)")
    print(f"   (threshold: {HOT_SIGMA} robust sigma from the typical pixel)")
    print("   Hot pixels usually come from CCD defects or high dark current;")
    print("   they should be masked or corrected in the X-ray images.")

    # --- 5. Stability --------------------------------------------------
    frame_means, drift_slope = frame_mean_drift(frames)
    expected_scatter = read_noise / np.sqrt(ny * nx)
    print(f"\n5. Drift of frame mean: {drift_slope:.4f} ADU per frame "
          f"({drift_slope * (n_frames - 1):.3f} ADU over the whole series)")
    print(f"   Scatter of frame means: {frame_means.std(ddof=1):.4f} ADU "
          f"(expected from read noise alone: {expected_scatter:.4f} ADU)")
    print("   If the observed scatter is much larger than expected, or the drift")
    print("   is large compared to it, the offset is not stable (warm-up, temperature,")
    print("   electronics). Then one master bias is not enough for the whole series.")

    # --- 6. Row/column structure --------------------------------------
    row_profile = master_bias.mean(axis=1)
    column_profile = master_bias.mean(axis=0)
    # A profile averages many pixels, so random noise is small there;
    # a large peak-to-peak value means a real readout pattern.
    print(f"\n6. Peak-to-peak of row profile:    {np.ptp(row_profile):.3f} ADU")
    print(f"   Peak-to-peak of column profile: {np.ptp(column_profile):.3f} ADU")
    print("   Large values mean stripes from the CCD readout (amplifier or")
    print("   column offsets). Look at the profile plot to see which direction.")

    make_plots(master_bias, temporal_std, frame_means, hot_mask, noisy_mask, read_noise)


if __name__ == "__main__":
    main()
