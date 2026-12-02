"""
Evalua el modelo de ensamblado (el que sirve el backend en produccion) contra las
1300+ predicciones base ya calculadas en X_ensemble.npy / y_labels_ensemble.npy, y
genera una matriz de confusion real para diagnosticar que instrumentos se confunden
entre si (ej. bombo/cajon, quena/otros vientos).

Uso:
    python Evaluate_Model.py

Genera en ML/Notebooks/:
    - confusion_matrix.png   (mapa de calor normalizado por fila)
    - confusion_matrix.csv   (matriz cruda, instrumento real x instrumento predicho)
    - Imprime en consola el classification_report y las 2 confusiones mas frecuentes
      por instrumento (excluyendo la diagonal).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

NOTEBOOKS_DIR = os.path.join(os.path.dirname(__file__), "..", "Notebooks")
MODEL_PATH = os.path.join(NOTEBOOKS_DIR, "modelo_ensamblado_mejorado.keras")
X_PATH = os.path.join(NOTEBOOKS_DIR, "X_ensemble.npy")
Y_PATH = os.path.join(NOTEBOOKS_DIR, "y_labels_ensemble.npy")
LABELS_PATH = os.path.join(NOTEBOOKS_DIR, "ensemble_labels_order.txt")


def load_labels_order():
    with open(LABELS_PATH, encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def top_confusions(cm, labels, top_n=2):
    """Para cada instrumento real, devuelve con qué otros se confunde más seguido."""
    report = []
    for i, label in enumerate(labels):
        row = cm[i].copy()
        total = row.sum()
        row[i] = 0  # ignorar los aciertos (diagonal)
        confused_idx = np.argsort(row)[::-1][:top_n]
        confusions = [(labels[j], int(row[j])) for j in confused_idx if row[j] > 0]
        report.append((label, total, confusions))
    return report


def main():
    labels_order = load_labels_order()

    X = np.load(X_PATH, allow_pickle=True)
    y_true = np.load(Y_PATH, allow_pickle=True)

    model = load_model(MODEL_PATH)
    probs = model.predict(X, verbose=0)
    y_pred = np.array([labels_order[i] for i in np.argmax(probs, axis=1)])

    print("=== Classification report (modelo de ensamblado en producción) ===")
    print(classification_report(y_true, y_pred, digits=3))

    cm = confusion_matrix(y_true, y_pred, labels=labels_order)

    np.savetxt(
        os.path.join(NOTEBOOKS_DIR, "confusion_matrix.csv"),
        cm,
        fmt="%d",
        delimiter=",",
        header=",".join(labels_order),
        comments="",
    )

    print("\n=== Top confusiones por instrumento (real -> con qué se confunde) ===")
    for label, total, confusions in top_confusions(cm, labels_order):
        if not confusions:
            continue
        detail = ", ".join(f"{name} ({count}/{total})" for name, count in confusions)
        print(f"  {label}: {detail}")

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels_order)))
    ax.set_yticks(range(len(labels_order)))
    ax.set_xticklabels(labels_order, rotation=45, ha="right")
    ax.set_yticklabels(labels_order)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión — modelo de ensamblado (normalizada por fila)")

    for i in range(len(labels_order)):
        for j in range(len(labels_order)):
            value = cm_norm[i, j]
            if value > 0.01:
                ax.text(
                    j, i, f"{value:.2f}",
                    ha="center", va="center",
                    color="white" if value > 0.5 else "black",
                    fontsize=7,
                )

    fig.colorbar(im, ax=ax, label="Proporción de muestras reales")
    fig.tight_layout()
    out_path = os.path.join(NOTEBOOKS_DIR, "confusion_matrix.png")
    fig.savefig(out_path, dpi=150)
    print(f"\nMatriz de confusión guardada en: {out_path}")


if __name__ == "__main__":
    main()
