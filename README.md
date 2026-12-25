[![Cover: a low-poly model of the project](docs/cover.jpg)](https://main.dvp96gnnlun1.amplifyapp.com/projects/andean-instruments.html)

# Andean Musical Instrument Recognition

Upload a `.wav` recording and find out which of 12 instruments used in Andean music is playing. This repository holds the machine-learning notebooks and the Django REST API; the web app lives in [music-machine-learning-frontend](https://github.com/FilosofoCaucano/music-machine-learning-frontend).

**[The story of this project, with pictures](https://main.dvp96gnnlun1.amplifyapp.com/projects/andean-instruments.html)**

This is my undergraduate thesis, *Identificación de instrumentos de música andina utilizando técnicas de Machine Learning* (Universidad del Valle, Colombia, 2025). It is open access: [university repository](https://hdl.handle.net/10893/38602) · [Minciencias record](https://kujane.minciencias.gov.co/Record/UNIVALLE2_da5daec358c329dd7276a2fe337d4203).

## Results

Three approaches, each tested on 1,380 clips (20% of the dataset):

| Model | Input | Accuracy | Macro F1 |
|---|---|---:|---:|
| **CNN + MFCC** | Mel spectrogram and 20 MFCCs | **0.97** | **0.97** |
| SVM (RBF kernel) | Flattened mel spectrogram | 0.93 | 0.93 |
| Stacked ensemble | Outputs of 12 binary CNNs, one per instrument | 0.85 | 0.85 |

The hardest pair is bombo and cajón, two low-pitched drums. For the CNN, bombo reaches an F1 of 0.86 and cajón 0.80; every other instrument is at 0.99 or above.

Full reports: [CNN](ML/Notebooks/Entrenamiento_A_Multiclase.ipynb) · [SVM](ML/Notebooks/Entrenamiento_Maquina_Vectores.ipynb) · [ensemble](ML/Notebooks/Central_De_Entrenamiento.ipynb).

## Dataset

6,900 audio clips, 575 per instrument. The recordings are not included in this repository.

| Family | Instruments |
|---|---|
| Strings | Bandola, charango, guitar, requinto |
| Percussion | Bombo, cajón, chajchas, guacharaca |
| Wind | Ocarina, quena, toyo, zampoña |

## Architecture

```mermaid
flowchart LR
    N["Training notebooks<br/>ML/Notebooks"] -->|trained models| A["Django REST API<br/>Backend"]
    U["React web app"] -->|.wav file| A
    A -->|"instrument, probabilities,<br/>spectrogram, waveform"| U
```

| Endpoint | Purpose |
|---|---|
| `POST /api/upload/` | Upload audio in the `file` field; returns an `audio_id` |
| `GET /api/identify/<audio_id>/?model=cnn` | Classify it with `cnn` (default), `ensemble` or `svm` |

## Running the API

You need Python 3.11. The commands are for PowerShell on Windows, and the clone downloads about 500 MB of trained models.

```powershell
git clone https://github.com/FilosofoCaucano/music-machine-learning-backend.git
cd music-machine-learning-backend/Backend
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements_freeze.txt
python manage.py migrate
python manage.py runserver
```

The API runs at <http://127.0.0.1:8000>. Use `requirements_freeze.txt`, because the versions in `requirements.txt` no longer install.

The `svm` option also needs `svm_instrumentos.pkl` in `Backend/Api/ML/`. That file is too large for GitHub, but you can generate it with the SVM notebook and your own recordings.

## Limitations

- The notebooks include data augmentation (noise, pitch and speed changes) and split the data at random. Variants of one recording may fall in both training and test sets, so accuracy on new recordings could be lower.
- The API does not yet preprocess audio for the CNN and the ensemble exactly as the notebooks do, so its predictions may be less accurate than the table above.
- Each clip gets a single label, so it does not separate instruments playing together.

## Resumen en español

Trabajo de grado de Willian David Correa Valencia (Universidad del Valle, 2025). El sistema recibe un audio `.wav` e identifica cuál de 12 instrumentos de la música andina suena. Se compararon tres enfoques con 6.900 audios; el mejor, una CNN que combina espectrogramas y MFCC, alcanzó un 97 % de exactitud en la prueba.
