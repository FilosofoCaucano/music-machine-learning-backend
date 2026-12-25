"""Measures a model on the 1,380 clips that the CNN notebook kept for testing.

    python ML/evaluate.py path/to/DatasetsTrabajoGrado1              the CNN
    python ML/evaluate.py path/to/DatasetsTrabajoGrado1 ensemble     the ensemble, which takes longer

Every clip goes through the same code as the API, so this also shows if the preprocessing
of the API drifts away from the one in the notebooks.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Backend"))
from Utils.ML_Interface import INSTRUMENTS, identify_instrument  # noqa: E402

FAMILIES = ["Cuerda"] * 4 + ["Percusion"] * 4 + ["Viento"] * 4

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("dataset", type=Path)
parser.add_argument("model", nargs="?", default="cnn", choices=["cnn", "ensemble", "svm"])
options = parser.parse_args()

clips, labels = [], []
for label, (family, instrument) in enumerate(zip(FAMILIES, INSTRUMENTS)):
    found = sorted((options.dataset / family / instrument).glob("*.wav"), key=lambda clip: clip.name.lower())
    clips += found
    labels += [label] * len(found)

# The same split as Entrenamiento_A_Multiclase.ipynb.
_, test = train_test_split(np.arange(len(clips)), test_size=0.2, stratify=labels, random_state=42)

answers = []
for done, index in enumerate(test, 1):
    answers.append(INSTRUMENTS.index(identify_instrument(clips[index], options.model)[0]))
    if done % 100 == 0:
        print(f"{done} of {len(test)}", file=sys.stderr)

truth = [labels[index] for index in test]
print(classification_report(truth, answers, labels=range(12), target_names=INSTRUMENTS, digits=3, zero_division=0))
