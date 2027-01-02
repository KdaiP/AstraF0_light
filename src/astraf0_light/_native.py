from ctypes import (
    CDLL,
    POINTER,
    Structure,
    addressof,
    byref,
    c_char,
    c_char_p,
    c_float,
    c_int,
    c_size_t,
    c_ssize_t,
    c_void_p,
)
from pathlib import Path
import sys

import numpy as np

from ._audio import FORMATS, frame_count

_suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
_lib = CDLL(str(Path(__file__).with_name("astraf0_light" + _suffix)))
_lib.astraf0_backend.restype = c_char_p
_kernels = {
    np.dtype("float32"): _lib.astraf0_predict,
    np.dtype("float64"): _lib.astraf0_predict_f64,
    np.dtype("int16"): _lib.astraf0_predict_i16,
    np.dtype("int32"): _lib.astraf0_predict_i32,
    np.dtype("uint8"): _lib.astraf0_predict_u8,
}
for _fn in _kernels.values():
    _fn.argtypes = [c_void_p, c_size_t, c_float, c_void_p, c_void_p]
    _fn.restype = c_int

_strided = _lib.astraf0_predict_strided
_strided.argtypes = [c_void_p, c_size_t, c_ssize_t, c_int, c_float, c_void_p, c_void_p]
_strided.restype = c_int


class Clip(Structure):
    _fields_ = [
        ("audio", c_void_p),
        ("n", c_size_t),
        ("step", c_ssize_t),
        ("format", c_int),
        ("hz", c_void_p),
        ("confidence", c_void_p),
    ]


_byte_view = c_char.from_buffer
CLIP_DTYPE = np.dtype(Clip)
_batch = _lib.astraf0_predict_batch
_batch.argtypes = [c_void_p, c_size_t, c_float, POINTER(c_size_t)]
_batch.restype = c_int


def backend() -> str:
    name = _lib.astraf0_backend()
    if name is None:
        raise RuntimeError("Requested ASTRAF0_BACKEND is unavailable")
    return name.decode("ascii")


def _check_status(code, index=None):
    prefix = "" if index is None else f"clips[{index}]: "
    if code == -1:
        raise ValueError(prefix + "Non-finite PCM or invalid buffer layout")
    if code == -2:
        raise MemoryError(prefix + "Could not allocate inference workspace")
    if code == -3:
        raise RuntimeError("Requested ASTRAF0_BACKEND is unavailable")
    raise RuntimeError(f"Prediction failed with status {code}")


def pointer(x):
    if x.flags.c_contiguous and x.flags.writeable and x.size:
        return addressof(_byte_view(x))
    return x.ctypes.data


def run(x, threshold, index=None):
    y = np.empty((2, frame_count(len(x))), dtype=np.float32)
    ptr = pointer(y)
    if x.flags.c_contiguous and x.dtype in _kernels:
        code = _kernels[x.dtype](pointer(x), len(x), threshold, ptr, ptr + y.strides[0])
    else:
        step = x.strides[0] // x.itemsize
        code = _strided(
            pointer(x),
            len(x),
            step,
            FORMATS[x.dtype],
            threshold,
            ptr,
            ptr + y.strides[0],
        )
    if code:
        _check_status(code, index)
    return y[0], y[1]


def submit(descriptors, threshold, first=0):
    count = len(descriptors)
    address = (
        descriptors.ctypes.data if isinstance(descriptors, np.ndarray) else descriptors
    )
    failed = c_size_t()
    code = _batch(address, count, threshold, byref(failed))
    if code:
        _check_status(code, first + failed.value if failed.value < count else None)
