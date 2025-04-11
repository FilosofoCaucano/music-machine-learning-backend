# backend/Utils/ML_Interface.py

import os
import joblib
import librosa
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
import librosa.display
from django.apps import apps
from Utils.Audio_processor import audio_to_spectrogram

# 📌 BASE_DIR apunta al directorio Backend/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # → /Backend
MODEL_PATH = os.path.join(BASE_DIR, 'Api', 'ML', 'svm_instrumentos.pkl')

# 🔍 Verificación útil para depurar
print(f"📁 Ruta absoluta al modelo: {os.path.abspath(MODEL_PATH)}")
print(f"📦 ¿Existe el archivo?: {os.path.exists(MODEL_PATH)}")

# 🔥 Cargar modelo SVM una sola vez en memoria
try:
    SVM_MODEL = joblib.load(MODEL_PATH)
    print("✅ Modelo SVM cargado exitosamente desde:", MODEL_PATH)
except Exception as e:
    SVM_MODEL = None
    print(f"❌ Error al cargar el modelo SVM: {e}")

# 🔹 Lista de instrumentos compatibles
INSTRUMENTS = [
    "Bandola", "Charango", "Guitarra", "Requinto", "Bombo", "Cajon",
    "Chajchas", "Guacharaca", "Ocarina", "Quena", "Toyo", "Zampoña"
]

def extract_mfcc(file_path):
    """Extrae MFCCs para el modelo SVM"""
    try:
        y, sr = librosa.load(file_path, sr=22050)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)
        return (mfcc_mean - np.mean(mfcc_mean)) / np.std(mfcc_mean)
    except Exception as e:
        print(f"❌ Error en extract_mfcc: {e}")
        return None

def generate_spectrogram(file_path):
    """Genera un espectrograma mel y lo devuelve en formato Base64"""
    try:
        y, sr = librosa.load(file_path, sr=22050)
        spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

        plt.figure(figsize=(10, 4))
        librosa.display.specshow(spectrogram_db, sr=sr, x_axis='time', y_axis='mel')
        plt.colorbar(format='%+2.0f dB')
        plt.title('Mel Spectrogram')
        plt.tight_layout()

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)
        spectrogram_image = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()

        return spectrogram_image
    except Exception as e:
        print(f"❌ Error en generate_spectrogram: {e}")
        return None

def classify_with_svm(audio_path):
    """Clasifica un audio con el modelo SVM"""
    if SVM_MODEL is None:
        print("❌ Modelo SVM no disponible.")
        return "Error", [], None

    print("🔍 Clasificando con SVM...")
    features = extract_mfcc(audio_path)
    if features is None:
        print("⚠️ No se pudieron extraer características MFCC.")
        return "Error", [], None

    try:
        prediction = SVM_MODEL.predict([features])[0]  # El resultado puede ser índice o nombre

        # 🔄 Compatibilidad: índice o nombre como salida
        if isinstance(prediction, str):
            detected_instrument = prediction
            instrument_index = INSTRUMENTS.index(prediction) if prediction in INSTRUMENTS else -1
        else:
            instrument_index = int(prediction)
            detected_instrument = INSTRUMENTS[instrument_index]

        predictions = [0] * len(INSTRUMENTS)
        if instrument_index != -1:
            predictions[instrument_index] = 1.0

        print(f"🎵 Instrumento detectado (SVM): {detected_instrument}")
        return detected_instrument, predictions, None
    except Exception as e:
        print(f"❌ Error durante la predicción SVM: {e}")
        return "Error", [], None

def classify_with_cnn(audio_path):
    """Clasifica un audio con el modelo CNN"""
    model = apps.get_app_config('Api').MULTICLASS_MODEL
    if model is None:
        print("❌ Modelo CNN no disponible.")
        return "Error", [], None

    print("🔍 Generando espectrograma para CNN...")
    spectrogram = audio_to_spectrogram(audio_path)
    if spectrogram is None:
        print("⚠️ Error generando espectrograma.")
        return "Error", [], None

    try:
        predictions = model.predict(spectrogram)[0]
        detected_class = int(np.argmax(predictions))
        detected_instrument = INSTRUMENTS[detected_class]
        spectrogram_image = generate_spectrogram(audio_path)

        print(f"🎵 Instrumento detectado (CNN): {detected_instrument}")
        return detected_instrument, predictions.tolist(), spectrogram_image
    except Exception as e:
        print(f"❌ Error durante la predicción CNN: {e}")
        return "Error", [], None

def identify_instrument(audio_path, model_type):
    """Clasifica un audio según el modelo seleccionado"""
    print(f"📦 Modelo seleccionado: {model_type}")
    if model_type == "svm":
        return classify_with_svm(audio_path)
    else:
        return classify_with_cnn(audio_path)
    
def generate_waveform(file_path):
    """Genera una imagen de la forma de onda del audio en formato Base64"""
    try:
        y, sr = librosa.load(file_path, sr=22050)

        plt.figure(figsize=(10, 2))
        librosa.display.waveshow(y, sr=sr)
        plt.title('Forma de onda')
        plt.tight_layout()

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)
        waveform_image = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()

        return waveform_image
    except Exception as e:
        import traceback
        print("❌ Error en generate_waveform:")
        traceback.print_exc()
        return None

    
