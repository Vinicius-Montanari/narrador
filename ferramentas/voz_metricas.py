"""Mede o "estilo" de uma voz para comparar narrações de forma objetiva.

Métricas: ritmo (palavras/s), pausas, tom (F0), expressividade (variação de tom e volume),
brilho/timbre (centróide, MFCC) e chiado (energia acima de 7 kHz, planicidade espectral).

Uso:  python ferramentas/voz_metricas.py arquivo1.mp3 [arquivo2.wav ...]
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache

import torch  # noqa: F401  (carrega as DLLs do CUDA/cuBLAS que o faster-whisper usa no Windows)
import librosa
import numpy as np

SR = 24000


@lru_cache(maxsize=1)
def _whisper():
    from faster_whisper import WhisperModel

    return WhisperModel("small", device="cuda", compute_type="int8_float16")


def words(y16: np.ndarray):
    segs, _ = _whisper().transcribe(y16, language="en", word_timestamps=True, beam_size=1,
                                    condition_on_previous_text=False)
    out = []
    for s in segs:
        out += [(w.start, w.end, w.word.strip()) for w in (s.words or [])]
    return out


def analyze(path: str) -> dict:
    y, _ = librosa.load(path, sr=SR, mono=True)
    y16 = librosa.resample(y, orig_sr=SR, target_sr=16000)
    w = words(y16)
    m: dict = {"file": path, "dur": round(len(y) / SR, 2), "n_words": len(w)}
    if len(w) >= 3:
        gaps = np.array([w[i + 1][0] - w[i][1] for i in range(len(w) - 1)])
        speech_span = w[-1][1] - w[0][0]
        pauses = gaps[gaps >= 0.18]
        ends = [gaps[i] for i in range(len(gaps)) if w[i][2][-1:] in ".!?…"]
        m["wps"] = round(len(w) / speech_span, 2)                      # ritmo total
        m["artic_wps"] = round(len(w) / (speech_span - pauses.sum()), 2)  # ritmo sem pausas
        m["pauses_per_min"] = round(len(pauses) / speech_span * 60, 1)
        m["pause_mean"] = round(float(pauses.mean()), 3) if len(pauses) else 0.0
        m["sent_pause"] = round(float(np.mean(ends)), 3) if ends else None
        m["text"] = " ".join(x[2] for x in w)

    f0, voiced, _ = librosa.pyin(y, fmin=70, fmax=420, sr=SR, frame_length=2048)
    f0 = f0[voiced & ~np.isnan(f0)]
    if f0.size:
        st = 12 * np.log2(f0 / np.median(f0))
        m["f0_hz"] = round(float(np.median(f0)), 1)
        m["f0_range_st"] = round(float(np.percentile(st, 90) - np.percentile(st, 10)), 2)
        m["f0_std_st"] = round(float(st.std()), 2)

    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-9)
    act = db > db.max() - 35
    m["loud_std_db"] = round(float(db[act].std()), 2)

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    frame_db = 10 * np.log10(S.sum(0) + 1e-12)
    speech = frame_db > frame_db.max() - 30
    Ss = S[:, speech]
    m["centroid_hz"] = round(float(np.median(librosa.feature.spectral_centroid(S=np.sqrt(Ss), sr=SR))), 0)
    m["hf_ratio_db"] = round(float(10 * np.log10(Ss[freqs > 7000].sum() / Ss[(freqs > 100) & (freqs < 4000)].sum())), 2)
    m["flatness"] = round(float(np.median(librosa.feature.spectral_flatness(S=np.sqrt(Ss)))), 4)
    # chiado no silêncio: energia acima de 4 kHz nos trechos sem fala
    quiet = frame_db < frame_db.max() - 45
    m["noise_floor_db"] = round(float(10 * np.log10(S[:, quiet].mean() + 1e-12)), 1) if quiet.any() else None
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    m["mfcc"] = [round(float(v), 2) for v in mfcc[:, act[: mfcc.shape[1]] if act.size >= mfcc.shape[1] else slice(None)].mean(1)]
    return m


# Pesos/escala de cada métrica para a distância de estilo (escala ≈ "diferença perceptível").
SCALE = {"wps": 0.25, "artic_wps": 0.3, "pause_mean": 0.12, "pauses_per_min": 6, "f0_hz": 12,
         "f0_range_st": 1.5, "f0_std_st": 0.6, "loud_std_db": 1.5, "centroid_hz": 250, "flatness": 0.01}


def distance(a: dict, ref: dict, timbre_weight: float = 1.0) -> tuple[float, dict]:
    parts = {}
    for k, s in SCALE.items():
        if a.get(k) is not None and ref.get(k) is not None:
            parts[k] = round(abs(a[k] - ref[k]) / s, 2)
    if a.get("mfcc") and ref.get("mfcc"):
        d = np.array(a["mfcc"][1:13]) - np.array(ref["mfcc"][1:13])
        parts["timbre"] = round(float(np.sqrt((d**2).mean()) / 4) * timbre_weight, 2)
    return round(float(np.sqrt(np.mean(np.square(list(parts.values()))))), 3), parts


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for p in sys.argv[1:]:
        r = analyze(p)
        r.pop("mfcc")
        print(json.dumps(r, ensure_ascii=False, indent=1))
