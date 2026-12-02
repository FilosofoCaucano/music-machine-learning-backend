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
from tensorflow.keras.models import load_model
from Utils.Audio_processor import audio_to_spectrogram

# 📍 Ruta base del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 🎯 Modelos preentrenados
SVM_PATH = os.path.join(BASE_DIR, 'Api', 'ML', 'svm_instrumentos.pkl')
CNN_PATH = os.path.join(BASE_DIR, 'Api', 'ML', 'multiclass_model_cnn_mfcc.keras')
ENSEMBLE_PATH = os.path.join(BASE_DIR, 'Api', 'ML', 'modelo_ensamblado_mejorado.keras')


# ✅ Cargar modelo SVM
try:
    SVM_MODEL = joblib.load(SVM_PATH)
    print("✅ Modelo SVM cargado desde:", SVM_PATH)
except Exception as e:
    SVM_MODEL = None
    print(f"❌ Error cargando modelo SVM: {e}")

# ✅ Cargar modelo CNN
try:
    CNN_MODEL = load_model(CNN_PATH)
    print("✅ Modelo CNN cargado desde:", CNN_PATH)
except Exception as e:
    CNN_MODEL = None
    print(f"❌ Error cargando modelo CNN: {e}")


# ✅ Cargar modelo Ensemble
try:
    ENSEMBLE_MODEL = load_model(ENSEMBLE_PATH)
    print("✅ Modelo Ensemble cargado desde:", ENSEMBLE_PATH)
except Exception as e:
    ENSEMBLE_MODEL = None
    print(f"❌ Error cargando modelo Ensemble: {e}")

# ✅ Cargar los 12 modelos base del ensamblado una sola vez (evita recargarlos en cada request)
BASE_MODEL_DIR = os.path.join(BASE_DIR, 'Api', 'ML')
BASE_MODEL_NAMES = [
    "bandola", "charango", "guitarra", "requinto", "bombo", "cajon",
    "chajchas", "guacharaca", "ocarina", "quena", "toyo", "zampoña"
]

BASE_MODELS = {}
for _name in BASE_MODEL_NAMES:
    try:
        _model_path = os.path.join(BASE_MODEL_DIR, f"modelo_{_name}.h5")
        BASE_MODELS[_name] = load_model(_model_path)
        print(f"✅ Modelo base '{_name}' cargado desde:", _model_path)
    except Exception as e:
        BASE_MODELS[_name] = None
        print(f"❌ Error cargando modelo base '{_name}': {e}")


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

def classify_with_ensemble(audio_path):
    spectrogram_input = audio_to_spectrogram(audio_path)
    if spectrogram_input is None:
        return "Error", [], None, None

    base_probs = []
    for name in BASE_MODEL_NAMES:
        model = BASE_MODELS.get(name)
        if model is None:
            print(f"⚠️ Modelo base '{name}' no disponible.")
            base_probs.append(0.0)
            continue
        try:
            prob = float(model.predict(spectrogram_input, verbose=0)[0][0])
        except Exception as e:
            print(f"⚠️ Falló modelo {name}: {e}")
            prob = 0.0
        base_probs.append(prob)

    base_probs_array = np.array(base_probs).reshape(1, -1)
    predictions = ENSEMBLE_MODEL.predict(base_probs_array, verbose=0)[0]

    label_path = os.path.join(BASE_MODEL_DIR, "ensemble_labels_order.txt")
    with open(label_path, encoding="utf-8") as f:
        ordered_labels = [line.strip() for line in f.readlines()]

    index = int(np.argmax(predictions))
    instrument = ordered_labels[index]

    # ✅ Generar imágenes para el frontend
    spectrogram_image = generate_spectrogram(audio_path)
    waveform_image = generate_waveform(audio_path)

    print(f"🎵 Instrumento detectado (Ensemble): {instrument}")
    return instrument, predictions.tolist(), spectrogram_image, waveform_image






def classify_with_svm(audio_path):
    if SVM_MODEL is None:
        print("❌ Modelo SVM no disponible.")
        return "Error", [], None, None

    features = extract_flat_spectrogram_for_svm(audio_path)
    if features is None:
        return "Error", [], None, None

    try:
        prediction = SVM_MODEL.predict([features])[0]
        probas = SVM_MODEL.predict_proba([features])[0]
        index = int(prediction)
        instrument = INSTRUMENTS[index]

        # Formar vector de probabilidades de longitud correcta
        probabilities = list(probas)

        spectrogram_image = generate_spectrogram(audio_path)
        waveform_image = generate_waveform(audio_path)

        print(f"🎵 Instrumento detectado (SVM): {instrument}")
        return instrument, probabilities, spectrogram_image, waveform_image

    except Exception as e:
        print(f"❌ Error en classify_with_svm: {e}")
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
            instrument, probabilities, spectrogram_image, waveform_image = classify_with_svm(audio_path)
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

def extract_flat_spectrogram_for_svm(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=None)
        spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
        spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

        # Ajustar tamaño
        target_shape = (128, 128)
        if spectrogram_db.shape[1] < target_shape[1]:
            spectrogram_db = np.pad(spectrogram_db,
                                    ((0, 0), (0, target_shape[1] - spectrogram_db.shape[1])),
                                    mode='constant')
        else:
            spectrogram_db = spectrogram_db[:, :target_shape[1]]

        return spectrogram_db.flatten()
    except Exception as e:
        print(f"❌ Error en extract_flat_spectrogram_for_svm: {e}")
        return None

def prepare_dual_input(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=16000)

        # ✅ Espectrograma
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)

        if mel_db.shape[1] < 128:
            mel_db = np.pad(mel_db, ((0, 0), (0, 128 - mel_db.shape[1])), mode='constant')
        else:
            mel_db = mel_db[:, :128]

        mel_db_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min())
        mel_db_norm = mel_db_norm[np.newaxis, ..., np.newaxis]  # (1, 128, 128, 1)

        # ✅ MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_scaled = (mfcc_mean - np.mean(mfcc_mean)) / np.std(mfcc_mean)
        mfcc_scaled = mfcc_scaled[np.newaxis, :]  # (1, 20)

        return {
            'spec_input': mel_db_norm,
            'mfcc_input': mfcc_scaled
        }

    except Exception as e:
        print(f"❌ Error en prepare_dual_input: {e}")
        return None


def classify_with_cnn(audio_path):
    if CNN_MODEL is None:
        print("❌ Modelo CNN no disponible.")
        return "Error", [], None, None

    dual_input = prepare_dual_input(audio_path)
    if dual_input is None:
        return "Error", [], None, None

    try:
        predictions = CNN_MODEL.predict(dual_input, verbose=0)[0]
        index = int(np.argmax(predictions))
        instrument = INSTRUMENTS[index]

        spectrogram_image = generate_spectrogram(audio_path)
        waveform_image = generate_waveform(audio_path)

        print(f"🎵 Instrumento detectado (CNN + MFCC): {instrument}")
        return instrument, predictions.tolist(), spectrogram_image, waveform_image

    except Exception as e:
        print(f"❌ Error en classify_with_cnn: {e}")
        return "Error", [], None, None

def generate_pie_chart(probabilities, labels):
    try:
        plt.figure(figsize=(6, 6))
        plt.pie(probabilities, labels=labels, autopct='%1.1f%%', startangle=140)
        plt.title("Distribución de probabilidades por instrumento")
        plt.tight_layout()

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()

        return image_base64
    except Exception as e:
        print(f"❌ Error en generate_pie_chart: {e}")
        return None
