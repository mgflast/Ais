"""Slice spacing for inference.

Ais rescales a tomogram in XY to the pixel size a model was trained at. In Z, every easymode
network was trained on slices 10 A apart, so at inference Z is resampled to 10 A as well and the
result resampled back to the tomogram's own slices. Within 5% of 10 A nothing is resampled, as in XY.
"""
import numpy as np

INFERENCE_APIX_Z = 10.0


def z_factor(volume_apix):
    """Slices at INFERENCE_APIX_Z per slice of a tomogram at volume_apix (A/px); 1.0 within 5%, or
    when the pixel size is unknown (<= 0)."""
    volume_apix = float(volume_apix)
    if volume_apix <= 0.0:
        return 1.0
    f = volume_apix / INFERENCE_APIX_Z
    return 1.0 if abs(1.0 - f) < 0.05 else f


def scale_volume_z(volume, factor):
    """Resample the first axis by factor: linear, anti-aliased when downsampling, as XY is."""
    if factor == 1.0:
        return volume
    from skimage.transform import resize
    n = max(1, int(round(volume.shape[0] * factor)))
    return resize(volume, (n, *volume.shape[1:]), order=1, anti_aliasing=True).astype(np.float32)


def unscale_z(volume, n_slices):
    """Resample the first axis of a model output back to n_slices (linear, ends aligned, as the
    CLI resamples XY back)."""
    if volume.shape[0] == n_slices:
        return volume
    from scipy.ndimage import zoom
    out = zoom(volume, (n_slices / volume.shape[0], 1.0, 1.0), order=1, prefilter=False)
    assert out.shape[0] == n_slices, (out.shape, n_slices)
    return out


def sample_slices(read, n_slices, centre, depth, step):
    """A (depth, Y, X) float32 stack centred on slice `centre`, its slices `step` tomogram slices
    apart (step = INFERENCE_APIX_Z / volume_apix), linearly interpolated, clipped at the ends as
    the unresampled stack is. read(indices) returns those slices as float."""
    pos = np.clip(centre + (np.arange(depth) - depth // 2) * step, 0, n_slices - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n_slices - 1)
    t = (pos - lo).astype(np.float32)[:, None, None]
    return (read(lo) * (1.0 - t) + read(hi) * t).astype(np.float32)
