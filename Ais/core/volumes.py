"""Volume files on disk: .mrc files and .zarr stores, both read through zarrfile. A .zarr store is a
single zip file, or a directory when the environment variable ZARRFILE_STORE is 'dir'.

Segmentations hold, per voxel, the network's confidence (0.0 - 1.0), stored as:
  'mrc8'    .mrc, int8 values 0-127 (MRC mode 0; signed, so 0-255 would not fit). The default.
  'mrc32'   .mrc, float32 values 0.0-1.0.
  'zarr8'   .zarr store (OME-Zarr), int8 values 0-127.
  'zarr32'  .zarr store, float32 values 0.0-1.0.
Readers tell them apart by the data type: int8 is 0-127, float is 0-1, any other integer type
(uint16 written by Ais up to 1.2.43, uint8, int16) is 0-255.
"""
import glob
import os
import shutil

import numpy as np

MRC_EXT = '.mrc'
ZARR_EXT = '.zarr'
VOLUME_EXTENSIONS = (MRC_EXT, ZARR_EXT)

SEGMENTATION_FORMATS = ('mrc8', 'mrc32', 'zarr8', 'zarr32')
DEFAULT_SEGMENTATION_FORMAT = 'mrc8'
_FORMAT_ALIASES = {'int8': 'mrc8', 'uint16': 'mrc8', 'float32': 'mrc32', 'zarr': 'zarr8'}


def segmentation_format(name):
    """The format for a --format value; raises ValueError for an unknown one."""
    fmt = _FORMAT_ALIASES.get(name, name)
    if fmt not in SEGMENTATION_FORMATS:
        raise ValueError(f"Unknown segmentation format '{name}' - choose one of {', '.join(SEGMENTATION_FORMATS)}.")
    return fmt


def volume_ext(output_format):
    return ZARR_EXT if output_format.startswith('zarr') else MRC_EXT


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
    if segmentation_format(output_format).endswith('8'):
        return np.clip(np.rint(seg * 127), 0, 127).astype(np.int8)
    return seg.astype(np.float32)


def threshold_for_dtype(threshold, dtype):
    """A threshold on the 0-255 scale, converted to the scale of a segmentation of this dtype."""
    dtype = np.dtype(dtype)
    if dtype.kind == 'f':
        return threshold / 255.0
    if dtype == np.int8:
        return threshold / 2.0
    return threshold
