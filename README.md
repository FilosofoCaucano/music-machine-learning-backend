[![Cover: a low-poly model of the project](docs/cover.jpg)](https://main.dvp96gnnlun1.amplifyapp.com/projects/andean-instruments.html)

# Andean Musical Instrument Recognition

[![tests](https://github.com/FilosofoCaucano/music-machine-learning-backend/actions/workflows/tests.yml/badge.svg)](https://github.com/FilosofoCaucano/music-machine-learning-backend/actions/workflows/tests.yml)

Upload a `.wav` recording and find out which of 12 instruments used in Andean music is playing. This repository holds the machine-learning notebooks and the Django REST API; the web app lives in [music-machine-learning-frontend](https://github.com/FilosofoCaucano/music-machine-learning-frontend).

**[Try it in your browser](https://filosofocaucano.github.io/music-machine-learning-frontend/)** · [The story of this project, with pictures](https://main.dvp96gnnlun1.amplifyapp.com/projects/andean-instruments.html)

This is my undergraduate thesis, *Identificación de instrumentos de música andina utilizando técnicas de Machine Learning* (Universidad del Valle, Colombia, 2025). It is open access: [university repository](https://hdl.handle.net/10893/38602) · [Minciencias record](https://kujane.minciencias.gov.co/Record/UNIVALLE2_da5daec358c329dd7276a2fe337d4203).

## Results

Three approaches, each tested on 1,380 clips (20% of the dataset):

| Model | Input | Accuracy | Macro F1 |
|---|---|---:|---:|
| **CNN + MFCC** | Mel spectrogram and 20 MFCCs | **0.97** | **0.97** |
| SVM (RBF kernel) | Flattened mel spectrogram | 0.93 | 0.93 |
| Stacked ensemble | Outputs of 12 binary CNNs, one per instrument | 0.85 | 0.85 |

The hardest pair is bombo and cajón, two low-pitched drums. For the CNN, bombo reaches an F1 of 0.86 and cajón 0.80; every other instrument is at 0.99 or above.

`ML/evaluate.py` repeats the test of the CNN and the ensemble through the code of the API, clip by clip.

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

With Docker:

```sh
git clone --depth 1 https://github.com/FilosofoCaucano/music-machine-learning-backend.git
cd music-machine-learning-backend
docker build -t andean-instruments Backend
docker run -p 8000:8000 andean-instruments
```

Or with Python 3.11, in PowerShell:

```powershell
cd music-machine-learning-backend/Backend
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

The clone downloads about 500 MB of trained models. The API runs at <http://127.0.0.1:8000>, and this asks it about one of the test recordings:

```sh
curl -F file=@Backend/tests/audio/chajchas.wav http://127.0.0.1:8000/api/upload/
curl "http://127.0.0.1:8000/api/identify/1/?model=cnn"
```

The `svm` option also needs `svm_instrumentos.pkl` in `Backend/Api/ML/`. That file is too large for GitHub, but you can generate it with the SVM notebook and your own recordings.

## Tests

```sh
cd Backend
python manage.py test
```

They check that each model gets its audio prepared exactly as in its notebook, and that the API recognises four free recordings that are not in the dataset. GitHub runs them on Linux and Windows for every change, and builds the Docker image.

## Limitations

- The dataset comes from few recordings, cut into clips and multiplied with noise, pitch and speed changes. The split is random, so variants of one recording fall in both the training and the test set, and new recordings are harder. On [29 free recordings](ML/external_recordings.csv) from outside the dataset, the CNN names the exact instrument in 12 and the right family (strings, percussion or wind) in 23. [A later experiment](ML/Retrain) retrains the same network for those recordings and names 15.
- Each clip gets a single label, so it does not separate instruments playing together.

## Resumen en español

Trabajo de grado de Willian David Correa Valencia (Universidad del Valle, 2025). El sistema recibe un audio `.wav` e identifica cuál de 12 instrumentos de la música andina suena. Se compararon tres enfoques con 6.900 audios; el mejor, una CNN que combina espectrogramas y MFCC, alcanzó un 97 % de exactitud en la prueba.

## Resumo em português

Trabalho de conclusão de curso de Willian David Correa Valencia (Universidad del Valle, Colômbia, 2025). O sistema recebe um áudio `.wav` e identifica qual de 12 instrumentos da música andina está tocando. Foram comparadas três abordagens com 6.900 áudios; a melhor, uma CNN que combina espectrogramas e MFCC, alcançou 97% de acurácia no teste.
