"""Dibuja el audio: el espectrograma y la forma de onda, en PNG y base64 para la página."""
import base64
import io

import librosa
import librosa.display
import matplotlib
import numpy as np

matplotlib.use("Agg")  # Sin ventanas: esto corre en un servidor.
import matplotlib.pyplot as plt  # noqa: E402


def _png(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def draw(path):
    """Las dos imágenes: (espectrograma, forma de onda)."""
    signal, sr = librosa.load(path, sr=22050)

    spectrogram, axes = plt.subplots(figsize=(10, 4), layout="constrained")
    decibels = librosa.power_to_db(librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=128), ref=np.max)
    image = librosa.display.specshow(decibels, sr=sr, x_axis="time", y_axis="mel", ax=axes)
    spectrogram.colorbar(image, ax=axes, format="%+2.0f dB")
    axes.set_title("Espectrograma mel")

    waveform, axes = plt.subplots(figsize=(10, 2), layout="constrained")
    librosa.display.waveshow(signal, sr=sr, ax=axes)
    axes.set_title("Forma de onda")

    return _png(spectrogram), _png(waveform)
