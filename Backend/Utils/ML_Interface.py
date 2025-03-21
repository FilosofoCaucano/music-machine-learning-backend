# backend/Utils/ML_Interface.py
import joblib
import librosa
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
from django.apps import apps
from Utils.Audio_processor import audio_to_spectrogram

# 🔥 Cargar modelo SVM una sola vez en memoria para optimizar rendimiento
try:
    SVM_MODEL = joblib.load("ML/Notebooks/svm_instrumentos.pkl")
    print("Modelo SVM cargado exitosamente.")
except Exception as e:
    SVM_MODEL = None
    print(f"Error al cargar el modelo SVM: {e}")

# 🔹 Lista de instrumentos compatibles con los modelos
INSTRUMENTS = [
    "Bandola", "Charango", "Guitarra", "Requinto", "Bombo", "Cajon",
    "Chajchas", "Guacharaca", "Ocarina", "Quena", "Toyo", "Zampoña"
]

def extract_mfcc(file_path):
    """ Extrae MFCCs para el modelo SVM """
    try:
        y, sr = librosa.load(file_path, sr=22050)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)  # Convertir en vector de características normalizadas
        return (mfcc_mean - np.mean(mfcc_mean)) / np.std(mfcc_mean)  # 🔥 Normalización
    except Exception as e:
        print(f"Error en extract_mfcc: {e}")
        return None

def generate_spectrogram(file_path):
    """ Genera un espectrograma mel y lo devuelve en formato Base64 """
    try:
        y, sr = librosa.load(file_path, sr=22050)
        spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

        # Crear imagen del espectrograma
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(spectrogram_db, sr=sr, x_axis='time', y_axis='mel')
        plt.colorbar(format='%+2.0f dB')
        plt.title('Mel Spectrogram')
        plt.tight_layout()

        # Guardar imagen en base64
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)
        spectrogram_image = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()

        return spectrogram_image
    except Exception as e:
        print(f"Error en generate_spectrogram: {e}")
        return None

def classify_with_svm(audio_path):
    """ Clasifica un audio con el modelo SVM """
    if SVM_MODEL is None:
        return "Error", [], None  # Si el modelo no está cargado

    # Extraer características y predecir
    features = extract_mfcc(audio_path)
    if features is None:
        return "Error", [], None  # Si la extracción de características falla

    instrument_index = np.argmax(SVM_MODEL.predict([features]))
    detected_instrument = INSTRUMENTS[instrument_index]
    predictions = [0] * len(INSTRUMENTS)
    predictions[instrument_index] = 1.0  # El 100% en la clase detectada

    return detected_instrument, predictions, None  # 🔥 SVM no necesita espectrograma

def classify_with_cnn(audio_path):
    """ Clasifica un audio con el modelo CNN """
    model = apps.get_app_config('Api').MULTICLASS_MODEL
    if model is None:
        return "Error", [], None  # Si el modelo no está cargado

    # Generar espectrograma para CNN
    spectrogram = audio_to_spectrogram(audio_path)
    if spectrogram is None:
        return "Error", [], None

    # Predicción con CNN
    predictions = model.predict(spectrogram)[0]
    detected_class = np.argmax(predictions)
    detected_instrument = INSTRUMENTS[detected_class]

    # Generar imagen del espectrograma
    spectrogram_image = generate_spectrogram(audio_path)

    return detected_instrument, predictions.tolist(), spectrogram_image

def identify_instrument(audio_path, model_type):
    """ Clasifica un audio según el modelo seleccionado """
    if model_type == "svm":
        return classify_with_svm(audio_path)
    else:
        return classify_with_cnn(audio_path)
