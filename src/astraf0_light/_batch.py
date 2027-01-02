import numpy as np

from ._audio import FORMATS, frame_count, prepare
from ._native import CLIP_DTYPE, Clip, pointer, run, submit

_MAX_SHARED_FRAMES = 131072
_MIN_LIST_SIZE = 16
_MIN_MATRIX_ROWS = 4
_MAX_PACKED_SAMPLES = 4096
_MAX_PACKED_BYTES = 1024**2
_MAX_AVERAGE_BYTES = 4096
_INPUT_BYTES = 4 * 1024**2
_INPUT_COUNT = 4096


def _equal_outputs(descriptors, frames, threshold, rows, offset):
    count = len(descriptors)
    limit = _MAX_SHARED_FRAMES // frames
    results = []
    for start in range(0, count, limit):
        part = descriptors[start : start + limit]
        y = np.empty((2, len(part), frames), dtype=np.float32)
        hz = pointer(y) + rows[: len(part)] * y.strides[1]
        part["hz"] = hz
        part["confidence"] = hz + y.strides[0]
        results.extend(zip(y[0], y[1]))
    submit(descriptors, threshold, offset)
    return results


def _rows(x, frames, threshold, offset=0):
    count, n = x.shape
    descriptors = np.empty(count, dtype=CLIP_DTYPE)
    rows = np.arange(count, dtype=np.intp)
    descriptors["audio"] = pointer(x) + rows * x.strides[0]
    descriptors["n"] = n
    descriptors["step"] = x.strides[1] // x.itemsize
    descriptors["format"] = FORMATS[x.dtype]
    return _equal_outputs(descriptors, frames, threshold, rows, offset)


def _arrays(clips, threshold, offset=0):
    clips = tuple(clips)
    first = clips[0]
    if type(first) is not np.ndarray or first.ndim != 1 or first.dtype not in FORMATS:
        return None
    dtype = first.dtype
    if not all(
        type(x) is np.ndarray and x.ndim == 1 and x.dtype == dtype for x in clips
    ):
        return None
    count = len(clips)
    sizes = np.fromiter(map(len, clips), dtype=np.intp, count=count)
    longest = int(sizes.max())
    if frame_count(longest) > _MAX_SHARED_FRAMES:
        return None
    pack = longest < _MAX_PACKED_SAMPLES and sizes.sum() * dtype.itemsize <= min(
        _MAX_PACKED_BYTES, count * _MAX_AVERAGE_BYTES
    )
    equal = sizes.min() == longest
    if pack and equal:
        return _rows(
            np.asarray(clips, dtype=dtype), frame_count(first.size), threshold, offset
        )
    if not equal:
        frames = frame_count(sizes)
        total = frames.sum()
        if total > _MAX_SHARED_FRAMES:
            return None

    descriptors = np.empty(count, dtype=CLIP_DTYPE)
    if pack:
        x = np.concatenate(clips, dtype=dtype)
        descriptors["audio"] = pointer(x) + (sizes.cumsum() - sizes) * x.itemsize
    else:
        if not all(a.flags.c_contiguous and a.flags.aligned for a in clips):
            return None
        descriptors["audio"] = [pointer(a) for a in clips]
    descriptors["n"] = sizes
    descriptors["step"] = 1
    descriptors["format"] = FORMATS[dtype]
    if equal:
        return _equal_outputs(
            descriptors,
            frame_count(longest),
            threshold,
            np.arange(count, dtype=np.intp),
            offset,
        )
    return _ragged_outputs(descriptors, frames, total, threshold, offset)


def _ragged_outputs(descriptors, frames, total, threshold, offset):
    offsets = frames.cumsum() - frames
    y = np.empty((2, total), dtype=np.float32)
    hz = pointer(y) + offsets * y.itemsize
    descriptors["hz"] = hz
    descriptors["confidence"] = hz + y.strides[0]
    submit(descriptors, threshold, offset)
    a, c = y
    return [
        (a[i:j], c[i:j]) for i, j in zip(offsets.tolist(), (offsets + frames).tolist())
    ]


def _iterable(clips, threshold):
    resident = isinstance(clips, (list, tuple, np.ndarray))
    inputs, results = [], []
    total = size = 0
    for clip in clips:
        try:
            x = prepare(clip)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"clips[{len(results) + len(inputs)}]: {exc}") from exc
        inputs.append(x)
        total += frame_count(len(x))
        if not resident or x is not clip:
            size += x.nbytes
        del x, clip
        if size >= _INPUT_BYTES or len(inputs) >= _INPUT_COUNT:
            _submit_group(inputs, total, threshold, results)
            inputs.clear()
            total = size = 0
    if inputs:
        _submit_group(inputs, total, threshold, results)
    return results


def _submit_group(inputs, total, threshold, results):
    first = len(results)
    if len(inputs) == 1:
        results.append(run(inputs[0], threshold, first))
        return
    if len(inputs) >= _MIN_LIST_SIZE:
        group = _arrays(inputs, threshold, first)
        if group is not None:
            results.extend(group)
            return
    descriptors = (Clip * len(inputs))()
    shared = total <= _MAX_SHARED_FRAMES
    if shared:
        y = np.empty((2, total), dtype=np.float32)
        ptr = pointer(y)
        pitch = y.strides[0]
        hz, confidence = y
    start = 0
    for i, x in enumerate(inputs):
        frames = frame_count(len(x))
        if shared:
            end = start + frames
            results.append((hz[start:end], confidence[start:end]))
            start = end
        else:
            y = np.empty((2, frames), dtype=np.float32)
            ptr = pointer(y)
            pitch = y.strides[0]
            results.append((y[0], y[1]))
        descriptors[i] = (
            pointer(x),
            len(x),
            x.strides[0] // x.itemsize,
            FORMATS[x.dtype],
            ptr,
            ptr + pitch,
        )
        ptr += frames * y.itemsize
    submit(descriptors, threshold, first)


def run_batch(clips, threshold):
    if (
        type(clips) in (list, tuple)
        and _MIN_LIST_SIZE <= len(clips) <= _MAX_SHARED_FRAMES
    ):
        results = _arrays(clips, threshold)
        if results is not None:
            return results
    if isinstance(clips, np.ndarray):
        if clips.ndim != 2:
            raise ValueError("Expected a batch of mono recordings, one per row")
        frames = frame_count(clips.shape[1])
        if (
            len(clips) >= _MIN_MATRIX_ROWS
            and frames <= _MAX_SHARED_FRAMES
            and clips.dtype in FORMATS
            and clips.flags.aligned
            and clips.strides[1] % clips.itemsize == 0
        ):
            return _rows(np.asarray(clips), frames, threshold)
    return _iterable(clips, threshold)
