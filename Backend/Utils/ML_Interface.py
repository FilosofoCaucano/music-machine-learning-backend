"""Carga los modelos entrenados y dice qué instrumento suena."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from tensorflow.keras.models import load_model

from Utils.Audio_processor import cnn_input, ensemble_input, svm_input

MODELS = Path(__file__).resolve().parent.parent / "Api" / "ML"

# El orden en que la CNN y el SVM entregan sus probabilidades. También es el orden de la respuesta de la API.
INSTRUMENTS = [
    "Bandola", "Charango", "Guitarra", "Requinto", "Bombo", "Cajon",
    "Chajchas", "Guacharaca", "Ocarina", "Quena", "Toyo", "Zampoña",
]

# El ensamblado se entrenó con los instrumentos en orden alfabético, tanto a la entrada como a la salida.
ENSEMBLE_ORDER = (MODELS / "ensemble_labels_order.txt").read_text(encoding="utf-8").split()


class MissingModel(Exception):
    """El archivo del modelo no está en Api/ML. Pasa con el SVM, que no cabe en GitHub."""


@lru_cache(maxsize=None)
def model(name):
    """Cada modelo se carga la primera vez que hace falta y se queda en memoria."""
    path = MODELS / name
    if not path.exists():
        raise MissingModel(name)
    return joblib.load(path) if path.suffix == ".pkl" else load_model(path, compile=False)


def with_cnn(path):
    probabilities = model("multiclass_model_cnn_mfcc.keras").predict(cnn_input(path), verbose=0)[0]
    return int(np.argmax(probabilities)), probabilities


def with_ensemble(path):
    """Doce redes dicen qué tanto se parece a su instrumento, y una más decide con esos doce votos."""
    spectrogram = ensemble_input(path)
    votes = [model(f"modelo_{name}.h5").predict(spectrogram, verbose=0)[0][0] for name in ENSEMBLE_ORDER]
    output = model("modelo_ensamblado_mejorado.keras").predict(np.array([votes]), verbose=0)[0]
    by_name = dict(zip(ENSEMBLE_ORDER, output))
    probabilities = np.array([by_name[name.lower()] for name in INSTRUMENTS])
    return int(np.argmax(probabilities)), probabilities


def with_svm(path):
    svm = model("svm_instrumentos.pkl")
    features = svm_input(path)
    return int(svm.predict(features)[0]), svm.predict_proba(features)[0]


CLASSIFIERS = {"cnn": with_cnn, "ensemble": with_ensemble, "svm": with_svm}


def identify_instrument(path, classifier="cnn"):
    """El nombre del instrumento y la probabilidad de cada uno, en el orden de INSTRUMENTS."""
    index, probabilities = CLASSIFIERS[classifier](path)
    return INSTRUMENTS[index], [float(p) for p in probabilities]
