import unittest

import numpy as np

import astraf0_light as f0


def tone(hz):
    t = np.arange(f0.SAMPLE_RATE) / f0.SAMPLE_RATE
    return (0.4 * np.sin(2 * np.pi * hz * t)).astype("f4")


class TestPitch(unittest.TestCase):
    def test_tone(self):
        hz, confidence = f0.predict(tone(220))
        self.assertEqual(hz.shape, (101,))
        np.testing.assert_allclose(hz[10:-10], 220, atol=3)
        self.assertTrue((confidence[10:-10] > 0.30).all())

    def test_silence(self):
        hz, confidence = f0.predict(np.zeros(8000, dtype="int16"))
        np.testing.assert_array_equal(hz, np.zeros(51))
        np.testing.assert_array_equal(confidence, np.zeros(51))

    def test_batch(self):
        clips = [tone(220), (tone(440)[:8000] * 32768).astype("int16")]
        results = f0.predict_batch(clips)
        self.assertEqual(len(results), len(clips))
        for clip, result in zip(clips, results):
            np.testing.assert_array_equal(result, f0.predict(clip))
