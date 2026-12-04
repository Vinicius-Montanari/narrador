"""Qualidade de fonação (Praat): o que o ouvido percebe como voz "áspera", "quebrada" ou "com glitch".

  jitter_%   instabilidade de tom ciclo a ciclo   (voz limpa: < ~1.0)
  shimmer_%  instabilidade de volume ciclo a ciclo (voz limpa: < ~5–6)
  hnr_db     harmônico/ruído (maior = mais limpa)
  breaks     quebras de voz por segundo de fala vozeada
  unvoiced_% quadros sem voz dentro da fala

Uso:  python ferramentas/qualidade_voz.py arquivo1 [arquivo2 ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call


def measure(path: str) -> dict:
    y, sr = librosa.load(path, sr=24000, mono=True)
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    pitch = call(snd, "To Pitch (cc)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 500)
    pp = call([snd, pitch], "To PointProcess (cc)")
    report = call([snd, pitch, pp], "Voice report", 0, 0, 75, 500, 1.3, 1.6, 0.03, 0.45)
    vals = {}
    for line in report.splitlines():
        line = line.strip()
        for key, name in (("Jitter (local):", "jitter_%"), ("Shimmer (local):", "shimmer_%"),
                          ("Mean harmonics-to-noise ratio:", "hnr_db"),
                          ("Number of voice breaks:", "n_breaks"),
                          ("Fraction of locally unvoiced frames:", "unvoiced_%")):
            if line.startswith(key):
                tok = line[len(key):].strip().split()[0].rstrip("%")
                try:
                    vals[name] = float(tok)
                except ValueError:
                    vals[name] = None
    voiced_s = call(pitch, "Count voiced frames") * 0.01
    vals["breaks_per_s"] = round(vals.get("n_breaks", 0) / max(voiced_s, 1e-6), 3)
    vals.pop("n_breaks", None)
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in vals.items()}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"{'arquivo':48} jitter%  shimmer%  hnr_db  breaks/s  unvoiced%")
    for p in sys.argv[1:]:
        m = measure(p)
        print(f"{Path(p).stem[:48]:48} {m['jitter_%']:7.3f}  {m['shimmer_%']:8.3f}  {m['hnr_db']:6.2f}  "
              f"{m['breaks_per_s']:8.3f}  {m['unvoiced_%']:8.2f}")
