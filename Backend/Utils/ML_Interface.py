import os
import joblib
import librosa
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Evita errores por falta de interfaz gráfica
import matplotlib.pyplot as plt
import io
import base64
import librosa.display
from Utils.Audio_processor import audio_to_spectrogram

# 📍 Ruta base del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 🎯 Modelos preentrenados
SVM_PATH = os.path.join(BASE_DIR, 'Api', 'ML', 'svm_instrumentos.pkl')
CNN_PATH = os.path.join(BASE_DIR, 'Api', 'ML', 'multiclass_model.h5')
ENSEMBLE_PATH = os.path.join(BASE_DIR, 'Api', 'ML', 'modelo_ensamblado.h5')

# ✅ Cargar modelo SVM
try:
    SVM_MODEL = joblib.load(SVM_PATH)
    print("✅ Modelo SVM cargado desde:", SVM_PATH)
except Exception as e:
    SVM_MODEL = None
    print(f"❌ Error cargando modelo SVM: {e}")

# ✅ Cargar modelo CNN
try:
    from tensorflow.keras.models import load_model
    CNN_MODEL = load_model(CNN_PATH)
    print("✅ Modelo CNN cargado desde:", CNN_PATH)
except Exception as e:
    CNN_MODEL = None
    print(f"❌ Error cargando modelo CNN: {e}")

# ✅ Cargar modelo Ensemble
try:
    ENSEMBLE_MODEL = load_model(ENSEMBLE_PATH)  # 👈 Usa load_model de Keras
    print("✅ Modelo Ensemble cargado desde:", ENSEMBLE_PATH)
except Exception as e:
    ENSEMBLE_MODEL = None
    print(f"❌ Error cargando modelo Ensemble: {e}")


# 🎵 Etiquetas de instrumentos
INSTRUMENTS = [
    "Bandola", "Charango", "Guitarra", "Requinto", "Bombo", "Cajon",
    "Chajchas", "Guacharaca", "Ocarina", "Quena", "Toyo", "Zampoña"
]

# 🔍 Utilidades

def extract_mfcc(file_path):
    try:
        y, sr = librosa.load(file_path, sr=22050)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)
        return (mfcc_mean - np.mean(mfcc_mean)) / np.std(mfcc_mean)
    except Exception as e:
        print(f"❌ Error en extract_mfcc: {e}")
        return None

def generate_spectrogram(file_path):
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
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()

        return image_base64
    except Exception as e:
        print(f"❌ Error en generate_spectrogram: {e}")
        return None

def generate_waveform(file_path):
    try:
        y, sr = librosa.load(file_path, sr=22050)
        plt.figure(figsize=(10, 2))
        librosa.display.waveshow(y, sr=sr)
        plt.title('Forma de onda')
        plt.tight_layout()

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()

        return image_base64
    except Exception as e:
        print("❌ Error en generate_waveform:", e)
        return None

# 🔎 Clasificadores

def classify_with_svm(audio_path):
    if SVM_MODEL is None:
        print("❌ Modelo SVM no disponible.")
        return "Error", [], None

    features = extract_mfcc(audio_path)
    if features is None:
        return "Error", [], None

    try:
        prediction = SVM_MODEL.predict([features])[0]
        if isinstance(prediction, str):
            instrument = prediction
            index = INSTRUMENTS.index(prediction) if prediction in INSTRUMENTS else -1
        else:
            index = int(prediction)
            instrument = INSTRUMENTS[index]

        probabilities = [0] * len(INSTRUMENTS)
        if index != -1:
            probabilities[index] = 1.0

        print(f"🎵 Instrumento detectado (SVM): {instrument}")
        return instrument, probabilities, None
    except Exception as e:
        print(f"❌ Error en classify_with_svm: {e}")
        return "Error", [], None

def classify_with_cnn(audio_path):
    if CNN_MODEL is None:
        print("❌ Modelo CNN no disponible.")
        return "Error", [], None, None

    spectrogram_input = audio_to_spectrogram(audio_path)
    if spectrogram_input is None:
        return "Error", [], None, None

    try:
        predictions = CNN_MODEL.predict(spectrogram_input)[0]
        index = int(np.argmax(predictions))
        instrument = INSTRUMENTS[index]
        spectrogram_image = generate_spectrogram(audio_path)
        waveform_image = generate_waveform(audio_path)

        print(f"🎵 Instrumento detectado (CNN): {instrument}")
        return instrument, predictions.tolist(), spectrogram_image, waveform_image
    except Exception as e:
        print(f"❌ Error en classify_with_cnn: {e}")
        return "Error", [], None, None

def classify_with_ensemble(audio_path):
    if ENSEMBLE_MODEL is None:
        print("❌ Modelo Ensemble no disponible.")
        return "Error", [], None, None

    spectrogram_input = audio_to_spectrogram(audio_path)
    if spectrogram_input is None:
        return "Error", [], None, None

    try:
        predictions = ENSEMBLE_MODEL.predict(spectrogram_input)[0]
        index = int(np.argmax(predictions))
        instrument = INSTRUMENTS[index]
        spectrogram_image = generate_spectrogram(audio_path)
        waveform_image = generate_waveform(audio_path)

        print(f"🎵 Instrumento detectado (Ensemble): {instrument}")
        return instrument, predictions.tolist(), spectrogram_image, waveform_image
    except Exception as e:
        print(f"❌ Error en classify_with_ensemble: {e}")
        return "Error", [], None, None

# 🔧 Función principal

def identify_instrument(audio_path, selected_model):
    try:
        # Cargar y procesar el archivo de audio
        y, sr = librosa.load(audio_path, sr=16000)

        # Generar las imágenes base64
        spectrogram_image = generate_spectrogram(audio_path)  # Espectrograma
        waveform_image = generate_waveform(audio_path)  # Waveform

        if selected_model == "svm":
            # Predicción SVM
            instrument, probabilities, _ = classify_with_svm(audio_path)
        elif selected_model == "ensemble":
            # Predicción Ensemble
            instrument, probabilities, spectrogram_image, waveform_image = classify_with_ensemble(audio_path)
        else:
            # Predicción CNN
            instrument, probabilities, spectrogram_image, waveform_image = classify_with_cnn(audio_path)

        return instrument, probabilities, spectrogram_image, waveform_image

    except Exception as e:
        print(f"❌ Error en identify_instrument: {e}")
        return "Error", [], None, None


