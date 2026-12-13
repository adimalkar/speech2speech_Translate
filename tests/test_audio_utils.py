import unittest
import numpy as np
from src.utils.audio_utils import (
    calculate_rms_energy,
    normalize_audio,
    is_speech_active,
    remove_dc_offset,
    calculate_zero_crossing_rate,
    detect_audio_clipping,
    apply_pre_emphasis,
    resample_linear,
)


class TestAudioUtils(unittest.TestCase):
    def test_calculate_rms_energy(self):
        self.assertEqual(calculate_rms_energy(np.array([], dtype=np.int16)), 0.0)

        silence = np.zeros(1000, dtype=np.int16)
        self.assertEqual(calculate_rms_energy(silence), 0.0)

        sine = (np.sin(np.linspace(0, 2 * np.pi, 1000)) * 10000).astype(np.int16)
        rms = calculate_rms_energy(sine)
        self.assertGreater(rms, 5000)

        with_nan = np.array([np.nan, np.inf, -np.inf, 100.0, -100.0], dtype=np.float32)
        rms_nan = calculate_rms_energy(with_nan)
        self.assertTrue(np.isfinite(rms_nan))
        self.assertAlmostEqual(rms_nan, np.sqrt((100.0**2 + 100.0**2) / 5.0), places=5)

    def test_normalize_audio(self):
        empty = np.array([], dtype=np.int16)
        norm_empty = normalize_audio(empty)
        self.assertEqual(norm_empty.dtype, np.int16)
        self.assertEqual(len(norm_empty), 0)

        silence = np.zeros(100, dtype=np.float32)
        norm_silence = normalize_audio(silence)
        self.assertEqual(norm_silence.dtype, np.int16)
        self.assertTrue(np.all(norm_silence == 0))

        # Quiet 16-bit sine wave normalized to -20 dBFS -> target RMS ~ 3276.8
        quiet = (np.sin(np.linspace(0, 20 * np.pi, 2000)) * 300).astype(np.int16)
        normalized = normalize_audio(quiet, target_dbfs=-20.0)
        self.assertEqual(normalized.dtype, np.int16)
        self.assertAlmostEqual(calculate_rms_energy(normalized), 3276.8, delta=30.0)

        # Extreme positive target_dbfs should saturate cleanly without NaN/OverflowError
        saturated = normalize_audio(
            np.array([0, 10, -10], dtype=np.int16), target_dbfs=10000.0
        )
        self.assertEqual(saturated.tolist(), [0, 32767, -32768])

        # Non-finite target_dbfs rejected
        with self.assertRaises(ValueError):
            normalize_audio(quiet, target_dbfs=float("nan"))

    def test_is_speech_active(self):
        silence = np.zeros(256, dtype=np.int16)
        self.assertFalse(is_speech_active(silence, threshold_rms=500.0))

        quiet = np.full(256, 500, dtype=np.int16)
        self.assertFalse(is_speech_active(quiet, threshold_rms=500.0))

        loud = np.full(256, 800, dtype=np.int16)
        self.assertTrue(is_speech_active(loud, threshold_rms=500.0))

    def test_calculate_zero_crossing_rate(self):
        empty = np.array([], dtype=np.int16)
        self.assertEqual(calculate_zero_crossing_rate(empty), 0.0)
        single = np.array([100], dtype=np.int16)
        self.assertEqual(calculate_zero_crossing_rate(single), 0.0)
        self.assertEqual(
            calculate_zero_crossing_rate(np.array([0, 0, 0, 0], dtype=np.int16)), 0.0
        )

        # Negative samples separated by zero must not produce false zero crossings
        neg_with_zeros = np.array([-100, 0, -100, 0, -100], dtype=np.int16)
        self.assertEqual(calculate_zero_crossing_rate(neg_with_zeros), 0.0)

        pos_with_zeros = np.array([100, 0, 100, 0, 100], dtype=np.int16)
        self.assertEqual(calculate_zero_crossing_rate(pos_with_zeros), 0.0)

        # Real sign change across a zero sample counts once
        cross_via_zero = np.array([-100, 0, 100], dtype=np.int16)
        self.assertAlmostEqual(calculate_zero_crossing_rate(cross_via_zero), 0.5)

        alternating = np.array([100, -100, 100, -100], dtype=np.int16)
        self.assertAlmostEqual(calculate_zero_crossing_rate(alternating), 1.0)

    def test_detect_audio_clipping(self):
        empty = np.array([], dtype=np.int16)
        self.assertEqual(detect_audio_clipping(empty), (False, 0.0))

        clean_audio = np.array([100, 500, -200, 1000], dtype=np.int16)
        is_clipped, ratio = detect_audio_clipping(clean_audio)
        self.assertFalse(is_clipped)
        self.assertEqual(ratio, 0.0)

        # Create clipped audio (more than 1% exceeding 32700)
        clipped_audio = np.array([32750] * 50 + [1000] * 50, dtype=np.int16)
        is_clipped, ratio = detect_audio_clipping(clipped_audio)
        self.assertTrue(is_clipped)
        self.assertEqual(ratio, 0.5)

        # Regression: int16 min (-32768) must be detected rather than overflowing abs()
        neg_clipped = np.array([-32768] * 50 + [0] * 50, dtype=np.int16)
        is_clipped, ratio = detect_audio_clipping(neg_clipped)
        self.assertTrue(is_clipped)
        self.assertEqual(ratio, 0.5)

        with self.assertRaises(ValueError):
            detect_audio_clipping(clean_audio, clip_threshold=-1)
        with self.assertRaises(ValueError):
            detect_audio_clipping(clean_audio, max_clipped_ratio=1.5)

    def test_apply_pre_emphasis(self):
        single = np.array([1000], dtype=np.int16)
        self.assertEqual(apply_pre_emphasis(single).tolist(), [1000])

        audio = np.array([1000, 2000, 3000, 4000], dtype=np.int16)
        emphasized = apply_pre_emphasis(audio, coeff=0.97)
        self.assertEqual(len(emphasized), len(audio))
        self.assertEqual(emphasized[0], 1000)
        # y[1] = 2000 - 0.97 * 1000 = 1030
        self.assertEqual(emphasized[1], 1030)

    def test_resample_linear(self):
        # 100 samples at 100Hz -> resample to 200Hz should give 200 samples
        audio = np.linspace(0, 10000, 100).astype(np.int16)
        resampled = resample_linear(audio, orig_sr=100, target_sr=200)
        self.assertEqual(len(resampled), 200)
        self.assertEqual(resampled[0], audio[0])
        self.assertEqual(resampled[-1], audio[-1])

        same_rate = resample_linear(audio, orig_sr=16000, target_sr=16000)
        self.assertTrue(np.array_equal(same_rate, audio))

        with self.assertRaises(ValueError):
            resample_linear(audio, orig_sr=0, target_sr=16000)
        with self.assertRaises(ValueError):
            resample_linear(audio, orig_sr=16000, target_sr=-8000)
        with self.assertRaises(ValueError):
            resample_linear(audio, orig_sr=0, target_sr=0)

    def test_remove_dc_offset(self):
        empty = np.array([], dtype=np.int16)
        self.assertEqual(len(remove_dc_offset(empty)), 0)

        # Audio with +500 DC bias
        audio_biased = np.array([600, 400, 600, 400], dtype=np.int16)
        dc_free = remove_dc_offset(audio_biased)
        self.assertAlmostEqual(float(np.mean(dc_free)), 0.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
