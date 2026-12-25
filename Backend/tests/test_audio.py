"""Cada modelo tiene que recibir el audio como lo recibió en su entrenamiento."""
from pathlib import Path

import librosa
import numpy as np
from django.test import SimpleTestCase

from Utils.Audio_processor import cnn_input, ensemble_input, svm_input
from Utils.ML_Interface import ENSEMBLE_ORDER, INSTRUMENTS, identify_instrument

AUDIO = Path(__file__).parent / "audio"
CLIP = AUDIO / "ocarina.wav"


class PreprocessingTest(SimpleTestCase):
    def test_the_cnn_gets_the_mfcc_without_scaling(self):
        signal, sr = librosa.load(CLIP, sr=16000)
        expected = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=20).mean(axis=1)
        np.testing.assert_allclose(cnn_input(CLIP)["mfcc_input"][0], expected, rtol=1e-5)

    def test_the_cnn_gets_the_spectrogram_between_0_and_1(self):
        spectrogram = cnn_input(CLIP)["spec_input"]
        self.assertEqual(spectrogram.shape, (1, 128, 128, 1))
        self.assertEqual(spectrogram.min(), 0)
        self.assertAlmostEqual(float(spectrogram.max()), 1, places=4)

    def test_the_ensemble_gets_decibels(self):
        spectrogram = ensemble_input(CLIP)
        self.assertEqual(spectrogram.shape, (1, 128, 128, 1))
        self.assertEqual(spectrogram.max(), 0)
        self.assertLess(spectrogram.min(), -60)

    def test_the_svm_gets_one_flat_row(self):
        self.assertEqual(svm_input(CLIP).shape, (1, 128 * 128))

    def test_the_ensemble_order_is_alphabetical(self):
        self.assertEqual(ENSEMBLE_ORDER, sorted(name.lower() for name in INSTRUMENTS))


class RecognitionTest(SimpleTestCase):
    """Cuatro grabaciones que ningún modelo oyó en su entrenamiento."""

    def test_every_clip_is_recognised(self):
        for classifier in ("cnn", "ensemble"):
            for clip in sorted(AUDIO.glob("*.wav")):
                with self.subTest(classifier=classifier, clip=clip.stem):
                    instrument, probabilities = identify_instrument(clip, classifier)
                    self.assertEqual(instrument.lower(), clip.stem)
                    self.assertEqual(INSTRUMENTS[int(np.argmax(probabilities))], instrument)
                    self.assertAlmostEqual(sum(probabilities), 1, places=3)
