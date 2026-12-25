"""Prepara el audio para cada modelo, igual que en los cuadernos donde se entrenaron.

Un modelo solo funciona si recibe los mismos números con los que aprendió. Un cambio aquí no da
ningún error, pero tumba la exactitud. ML/evaluate.py la mide y tests/ vigila que no pase.
"""
import librosa
import numpy as np

SIZE = 128


def mel_decibels(path, sr=16000):
    """Espectrograma mel de 128 bandas en decibeles: los primeros 128 cuadros, o rellenado con ceros."""
    signal, sr = librosa.load(path, sr=sr)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=SIZE), ref=np.max)
    missing = SIZE - mel.shape[1]
    return np.pad(mel, ((0, 0), (0, missing))) if missing > 0 else mel[:, :SIZE]


def cnn_input(path):
    """El espectrograma entre 0 y 1, y el promedio de 20 MFCC tal como sale, sin normalizar."""
    mel = mel_decibels(path)
    mel = (mel - mel.min()) / (mel.max() - mel.min() + 1e-6)
    signal, sr = librosa.load(path, sr=16000)
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=20).mean(axis=1)
    return {"spec_input": mel[np.newaxis, ..., np.newaxis], "mfcc_input": mfcc[np.newaxis]}


def ensemble_input(path):
    """El espectrograma en decibeles, sin pasarlo a 0-1."""
    return mel_decibels(path)[np.newaxis, ..., np.newaxis]


def svm_input(path):
    """El espectrograma a la frecuencia original del archivo, aplanado en una sola fila."""
    return mel_decibels(path, sr=None).reshape(1, -1)
