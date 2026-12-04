"""Detector de glitches em narração TTS.

Procura:
  click     - estalo curto (<3 ms) de banda larga: energia >6 kHz salta muito acima do entorno
  crack     - "quebra" de voz: o tom pula >4 semitons e volta dentro de uma mesma vogal
  dropout   - buraco de energia no meio da fala (<60 ms), soa como corte/engasgo
  buzz      - trecho com ruído/aspereza de vocoder: aperiodicidade alta onde deveria ser vogal
  junction  - salto de amostra na emenda entre frases (bug de concatenação)

Uso:  python ferramentas/glitch.py arquivo.wav [manifest.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

SR = 24000


def _runs(mask: np.ndarray):
    """Início/fim (inclusive/exclusivo) de cada sequência de True."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def detect(path: str, manifest: str | None = None) -> dict:
    y, _ = librosa.load(path, sr=SR, mono=True)
    events: list[dict] = []

    # ---------- clicks: energia de alta frequência em janelas de 1 ms vs. mediana de 30 ms ----------
    hp = sosfiltfilt(butter(4, 6000, "highpass", fs=SR, output="sos"), y)
    win = SR // 1000
    n = len(hp) // win
    e = 10 * np.log10(np.mean(hp[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    from scipy.ndimage import median_filter

    base = median_filter(e, size=31, mode="nearest")
    full = 10 * np.log10(np.mean(y[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    loud_ref = np.percentile(full, 95)
    spike = (e - base > 14) & (e > loud_ref - 45)
    for a, b in _runs(spike):
        if b - a <= 3:
            events.append({"t": round(a / 1000, 3), "kind": "click", "db": round(float((e[a:b] - base[a:b]).max()), 1)})

    # ---------- dropouts: frames de 5 ms muito abaixo dos vizinhos no meio da fala ----------
    hop = SR // 200
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop, center=True)[0]
    db = 20 * np.log10(rms + 1e-9)
    speech = db > loud_ref - 30
    for a, b in _runs(~speech):
        dur = (b - a) * 5
        if 10 <= dur <= 60 and a > 4 and b < len(db) - 4:
            before, after = db[a - 4 : a].mean(), db[b : b + 4].mean()
            if before > loud_ref - 22 and after > loud_ref - 22 and db[a:b].min() < loud_ref - 40:
                events.append({"t": round(a * 5 / 1000, 3), "kind": "dropout", "ms": dur})

    # ---------- cracks: salto de tom dentro de um trecho sonoro contínuo ----------
    f0, voiced, prob = librosa.pyin(y, fmin=70, fmax=500, sr=SR, frame_length=1024, hop_length=120)
    st = 12 * np.log2(np.where(voiced, f0, np.nan) / 100)
    for a, b in _runs(voiced):
        seg = st[a:b]
        if len(seg) < 6:
            continue
        jumps = np.abs(np.diff(seg))
        for i in np.where(jumps > 4)[0]:
            # pulo e volta em até 40 ms = quebra; pulo sustentado é mudança de entonação normal
            back = seg[i + 1 : i + 9]
            if back.size and np.nanmin(np.abs(back - seg[i])) < 1.5:
                events.append({"t": round((a + i) * 120 / SR, 3), "kind": "crack",
                               "st": round(float(jumps[i]), 1)})

    # ---------- buzz: aperiodicidade alta em trecho que o pyin considera vozeado com baixa confiança ----------
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=120))
    flat = librosa.feature.spectral_flatness(S=S[(librosa.fft_frequencies(sr=SR, n_fft=1024) > 1000)
                                                 & (librosa.fft_frequencies(sr=SR, n_fft=1024) < 5000)])[0]
    m = min(len(flat), len(prob))
    loud_frames = np.interp(np.arange(m) * 120 / SR, np.arange(len(db)) * 5 / 1000, db) > loud_ref - 18
    rough = loud_frames & (prob[:m] < 0.25) & (flat[:m] > 0.08)
    for a, b in _runs(rough):
        if (b - a) * 5 >= 30:
            events.append({"t": round(a * 120 / SR, 3), "kind": "buzz", "ms": int((b - a) * 120 / SR * 1000)})

    # ---------- emendas ----------
    if manifest and Path(manifest).exists():
        for seg in json.loads(Path(manifest).read_text(encoding="utf-8"))["segments"]:
            for t in (seg["start"], seg["end"]):
                i = int(t * SR)
                if 1 < i < len(y) - 1 and abs(y[i] - y[i - 1]) > 0.05:
                    events.append({"t": round(t, 3), "kind": "junction"})

    events.sort(key=lambda e: e["t"])
    counts: dict = {}
    for ev in events:
        counts[ev["kind"]] = counts.get(ev["kind"], 0) + 1
    dur = len(y) / SR
    return {"file": path, "dur": round(dur, 1), "counts": counts,
            "per_min": round(len(events) / dur * 60, 1), "events": events}


def fmt(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = detect(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"{Path(r['file']).name}: {r['dur']} s  {r['counts']}  ({r['per_min']}/min)")
    for ev in r["events"]:
        extra = {k: v for k, v in ev.items() if k not in ("t", "kind")}
        print(f"  {fmt(ev['t'])}  {ev['kind']:8} {extra}")
