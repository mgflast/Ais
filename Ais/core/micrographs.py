"""2D micrographs as single-slice volumes.

Ais works on (Z, Y, X) volumes. A 2D .mrc image (a micrograph) reads as a (Y, X) array,
which every slice index in Ais would trip over. enable() makes mrcfile - and so zarrfile,
which hands .mrc files to mrcfile - present any 2D data array as a (1, Y, X) view, so a
micrograph opens, annotates, extracts, trains and segments like a one-slice tomogram.

Arrays with any other number of dimensions are returned unchanged, so tomograms are not
affected. Called once from Ais.main, i.e. for the `ais` GUI and CLI only.
"""
import mrcfile.mrcobject as _mrcobject

_original_data = _mrcobject.MrcObject.data


def _data_as_volume(self):
    data = _original_data.fget(self)
    if data is not None and data.ndim == 2:
        return data[None]
    return data


def enable():
    if _mrcobject.MrcObject.data is _original_data:
        _mrcobject.MrcObject.data = property(_data_as_volume, doc=_original_data.__doc__)
