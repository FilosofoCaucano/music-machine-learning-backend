# Retraining for recordings from outside

The CNN of the thesis scores 97% on its test, but the split was random and variants of one recording fall on both sides. On free recordings from outside it names 12 of 29. This experiment, made after the thesis, trains **the same network** (108,044 weights) to do better there.

What changes is the training:

- **Balance by recording.** Every step draws the same number of examples of each instrument and, inside it, of each original fragment.
- **Another room, another microphone.** Each clip is changed on the fly: pitch, speed, equaliser, echo, noise and small gaps.
- **Loudness and length say nothing.** The spectrogram is relative to its loudest point, and a short clip starts again instead of being filled with silence.
- **It listens for longer.** It averages up to five overlapping windows instead of the first four seconds.
- The 70 files called "Bombo" inside the folder of the cajón are left out.

## Results

| Test | CNN of the thesis | Retrained |
|---|---:|---:|
| 29 free recordings from outside: exact instrument | 12 | **15** |
| The same, right family | 24 | **26** |
| Dataset fragments kept out of the training | not measured | 85.5% |

Both columns were measured with the code of the web app; the API of the thesis gives 23 in the second row. The last row comes from a first training that kept a fifth of the fragments apart; that version named 11 of the 29. The final one learned from every fragment. The 29 recordings were never used to train or to choose settings, but there are only 29 and both versions were tried on them: three more is a good sign, not a proof. More recordings per instrument would help more than any change in the training.

The web app still uses the network of the thesis.

## Running it

```sh
pip install numpy torch
python mels.py path/to/dataset          # writes mels.npz
python train.py mels.npz out --minutes 11
python export.py out.pt weights.bin
node compare.mjs path/to/web-app path/to/recordings weights.bin
```
