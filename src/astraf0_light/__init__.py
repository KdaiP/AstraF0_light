from . import _batch
from ._audio import HOP_LENGTH, SAMPLE_RATE, prepare as _prepare
from ._native import backend, run as _run

__all__ = [
    "predict",
    "predict_raw",
    "predict_batch",
    "predict_raw_batch",
    "backend",
    "SAMPLE_RATE",
    "HOP_LENGTH",
]


def _check_threshold(threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")


def predict(audio, *, threshold=0.30):
    _check_threshold(threshold)
    return _run(_prepare(audio), threshold)


def predict_raw(audio):
    return _run(_prepare(audio), -1.0)


def predict_batch(clips, *, threshold=0.30):
    _check_threshold(threshold)
    return _batch.run_batch(clips, threshold)


def predict_raw_batch(clips):
    return _batch.run_batch(clips, -1.0)
