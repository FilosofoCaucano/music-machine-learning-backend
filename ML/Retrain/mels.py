"""Turns every clip into the mel power the network hears (the same as src/recognizer/features.js), once."""
import re, sys, wave
from multiprocessing import Pool
from pathlib import Path
import numpy as np
SR, FFT, HOP, MELS = 16000, 2048, 512, 128
LOG = np.log(6.4) / 27
to_mel = lambda hz: hz / (200 / 3) if hz < 1000 else 15 + np.log(hz / 1000) / LOG
to_hz = lambda m: m * 200 / 3 if m < 15 else 1000 * np.exp(LOG * (m - 15))
edges = np.array([to_hz(to_mel(SR / 2) * i / (MELS + 1)) for i in range(MELS + 2)])
hz = np.arange(FFT // 2 + 1) * SR / FFT
BANK = np.stack([np.clip(np.minimum((hz - l) / (c - l), (h - hz) / (h - c)), 0, None) * 2 / (h - l) for l, c, h in zip(edges, edges[1:], edges[2:])])
HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FFT) / FFT)

def mel_power(y):
    p = np.pad(np.asarray(y, np.float64), FFT // 2)
    n = 1 + (len(p) - FFT) // HOP
    f = np.lib.stride_tricks.sliding_window_view(p, FFT)[::HOP][:n] * HANN
    return (np.abs(np.fft.rfft(f)) ** 2 @ BANK.T).T

def resample(y, sr):
    """Band-limited, through the FFT."""
    if sr == SR: return y
    n = int(round(len(y) * SR / sr)); F = np.fft.rfft(np.pad(y, (0, sr // 4)))
    m = int(round((len(y) + sr // 4) * SR / sr)); G = np.zeros(m // 2 + 1, complex); k = min(len(F), len(G)); G[:k] = F[:k]
    return np.fft.irfft(G, m)[:n] * m / (len(y) + sr // 4)

def load(path):
    if str(path).endswith(".mp3"):
        import soundfile
        y, sr = soundfile.read(path); y = y if y.ndim == 1 else y.mean(1)
        return resample(y, sr)
    with wave.open(str(path)) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth(); raw = w.readframes(w.getnframes())
    if sw == 2: y = np.frombuffer(raw, "<i2") / 32768
    elif sw == 3: y = np.frombuffer(b"".join(b"\0" + raw[i:i + 3] for i in range(0, len(raw), 3)), "<i4") / 2 ** 31
    else: raise ValueError(sw)
    return resample(y.reshape(-1, ch).mean(1), sr)

def one(p):
    y = load(p)[:30 * SR]
    return np.log10(np.maximum(mel_power(y), 1e-10)).astype(np.float16)

if __name__ == "__main__":
    root = Path(sys.argv[1]); files = sorted(root.glob("*/*/*.wav"))
    with Pool(3) as pool: M = pool.map(one, files, chunksize=40)
    np.savez("mels.npz", data=np.concatenate([m.T for m in M]), lengths=[m.shape[1] for m in M], names=[f"{p.parent.name}/{p.stem}" for p in files])
    print(len(M), sum(m.shape[1] for m in M))
