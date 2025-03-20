#Audio_procressor.py dentro de Utils
import librosa
import numpy as np

def audio_to_spectrogram(file_path, image_size=(128, 128)):
    # Cargar el audio
    y, sr = librosa.load(file_path, sr=16000)
    # Crear espectrograma mel
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=image_size[0])
    # Convertir a escala logarítmica
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    # Redimensionar a 128x128
    resized_spec = np.resize(log_mel_spec, image_size)
    # Normalizar entre 0 y 1
    normalized_spec = (resized_spec - resized_spec.min()) / (resized_spec.max() - resized_spec.min())
    # Dar forma final `(1, 128, 128, 1)`
    input_spec = normalized_spec.reshape((1, image_size[0], image_size[1], 1))
    return input_spec
