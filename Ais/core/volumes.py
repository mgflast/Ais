"""Volume files on disk: .mrc files and .zarr stores (directories), both read through zarrfile.

Segmentations hold, per voxel, the network's confidence (0.0 - 1.0). How that is stored:
  'int8'     values 0-127, one byte per voxel (MRC mode 0). The default. Mode 0 is signed, so 0-255
             does not fit: values above 127 would read as negative in mrcfile, ChimeraX and napari.
  'uint16'   values 0-255, two bytes per voxel (MRC mode 6). What ais segment wrote up to 1.2.43:
             the array is uint8, which mrcfile stores as uint16 because MRC has no unsigned 8-bit mode.
  'float32'  values 0.0-1.0, four bytes per voxel (MRC mode 2).
  'zarr'     int8 values 0-127 in a compressed .zarr store (an OME-Zarr directory).
Readers tell them apart by the data type: int8 is 0-127, float is 0-1, any other integer type
(uint8, uint16, and int16 from older tools) is 0-255.
"""
import glob
import os
import shutil

import numpy as np

MRC_EXT = '.mrc'
ZARR_EXT = '.zarr'
VOLUME_EXTENSIONS = (MRC_EXT, ZARR_EXT)

SEGMENTATION_FORMATS = ('int8', 'uint16', 'float32', 'zarr')
DEFAULT_SEGMENTATION_FORMAT = 'int8'


def volume_ext(output_format):
    return ZARR_EXT if output_format == 'zarr' else MRC_EXT


def is_volume(path):
    return os.path.splitext(path)[-1] in VOLUME_EXTENSIONS


def strip_volume_ext(path):
    root, ext = os.path.splitext(path)
    return root if ext in VOLUME_EXTENSIONS else path


def glob_volumes(pattern):
    """glob for a pattern that ends in '.mrc', returning the matching .mrc files and .zarr stores."""
    stem = pattern[:-len(MRC_EXT)] if pattern.endswith(MRC_EXT) else pattern
    return sorted(glob.glob(stem + MRC_EXT) + glob.glob(stem + ZARR_EXT))


def one_per_stem(paths):
    """Where a volume exists as both .mrc and .zarr, keep only the most recently written one."""
    newest = {}
    for p in paths:
        stem = strip_volume_ext(p)
        if stem not in newest or os.path.getmtime(p) > os.path.getmtime(newest[stem]):
            newest[stem] = p
    return sorted(newest.values())


def find_volume(path):
    """The existing volume for a path written as '<name>.mrc': the .mrc if it exists, else the .zarr, else None."""
    stem = strip_volume_ext(path)
    for ext in VOLUME_EXTENSIONS:
        if os.path.exists(stem + ext):
            return stem + ext
    return None


_ZARR_DIR_MARKERS = ('.zgroup', '.zarray', '.zattrs', 'zarr.json')


def remove_volume(path):
    """Delete a .mrc file or a .zarr store. A directory is only deleted if it is empty or a zarr
    store; anything else raises OSError, so a directory of other data is never removed."""
    if os.path.isdir(path) and not os.path.islink(path):
        entries = os.listdir(path)
        if entries and not any(m in entries for m in _ZARR_DIR_MARKERS):
            raise OSError(f"not removing {path}: it is a directory that is not a zarr store")
        shutil.rmtree(path)
    else:
        os.remove(path)


def volume_nbytes(path):
    """Size on disk; for a .zarr store the total of its files."""
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(path) for f in files)
    return os.path.getsize(path)


def encode_segmentation(seg, output_format=DEFAULT_SEGMENTATION_FORMAT):
    """Turn a segmentation (float, 0.0 - 1.0) into the array that is written."""
    if output_format in ('int8', 'zarr'):
        return (seg * 127).astype(np.int8)
    if output_format == 'uint16':
        return (seg * 255).astype(np.uint8)
    if output_format == 'float32':
        return seg.astype(np.float32)
    raise ValueError(f"Unknown segmentation format '{output_format}' - choose one of {', '.join(SEGMENTATION_FORMATS)}.")


def threshold_for_dtype(threshold, dtype):
    """A threshold on the 0-255 scale, converted to the scale of a segmentation of this dtype."""
    dtype = np.dtype(dtype)
    if dtype.kind == 'f':
        return threshold / 255.0
    if dtype == np.int8:
        return threshold / 2.0
    return threshold
