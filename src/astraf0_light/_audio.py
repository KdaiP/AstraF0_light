import numpy as np

SAMPLE_RATE = 16000
HOP_LENGTH = 160

FORMATS = {
    np.dtype(name): code
    for code, name in enumerate(
        ("f4", "f8", "i2", "i4", "u1", "f2", "i1", "u2", "u4", "i8", "u8")
    )
}
_BYTESWAP = 16
FORMATS.update(
    {d.newbyteorder("S"): i | _BYTESWAP for d, i in FORMATS.items() if d.itemsize > 1}
)


def frame_count(samples):
    return samples // HOP_LENGTH + 1


def prepare(audio):
    a = np.asarray(audio)
    if a.ndim != 1 or a.dtype.kind not in "fiu":
        raise ValueError("Expected one-dimensional real PCM")

    if a.dtype not in FORMATS:
        return np.require(a, dtype=np.float32, requirements=["C", "A"])
    if a.flags.aligned and (a.flags.c_contiguous or a.strides[0] % a.itemsize == 0):
        return a
    return np.require(a, requirements=["C", "A"])
