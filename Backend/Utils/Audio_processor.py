# backend/Utils/Audio_processor.py
import librosa
import numpy as np
import cv2  # OpenCV para redimensionar correctamente

def audio_to_spectrogram(file_path, image_size=(128, 128), sr=16000):
    """
    Convierte un archivo de audio en un espectrograma Mel, normalizado y redimensionado.

    Parámetros:
    - file_path: Ruta del archivo de audio.
    - image_size: Tamaño deseado del espectrograma (por defecto 128x128).
    - sr: Frecuencia de muestreo (default 16000).

    Retorna:
    - Un array numpy (1, 128, 128, 1) listo para el modelo de ML.
    """
    try:
        # Cargar el audio
        y, sr = librosa.load(file_path, sr=sr)
        
        # Generar el espectrograma mel con hop_length optimizado
        hop_length = int(sr * 0.01)  # 10ms entre ventanas
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=image_size[0], hop_length=hop_length)
        
        # Convertir a escala logarítmica (dB)
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

        # Redimensionar correctamente con OpenCV
        resized_spec = cv2.resize(log_mel_spec, image_size, interpolation=cv2.INTER_AREA)

        # Normalizar entre 0 y 1 (manejo seguro de valores constantes)
        min_val, max_val = resized_spec.min(), resized_spec.max()
        if max_val > min_val:
            normalized_spec = (resized_spec - min_val) / (max_val - min_val)
        else:
            normalized_spec = np.zeros(image_size)  # En caso de que min y max sean iguales

        # Dar forma final `(1, 128, 128, 1)`
        input_spec = normalized_spec.reshape((1, image_size[0], image_size[1], 1))

        return input_spec

    except Exception as e:
        print(f"Error en audio_to_spectrogram: {e}")
        return None
