"""Instabilidade de voz frase a frase (Praat), comparando o mesmo texto em duas vozes.

Uso:  python ferramentas/por_frase.py "af_heart" "af_heart:0.8,af_nicole:0.2" [texto.md]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: F401,E402
import numpy as np  # noqa: E402
import parselmouth  # noqa: E402
from parselmouth.praat import call  # noqa: E402

from narrador import audio as A  # noqa: E402
from narrador.engines.kokoro_engine import KokoroEngine  # noqa: E402
from narrador.script import Speech, parse  # noqa: E402

SR = 24000


def phonation(y: np.ndarray) -> dict:
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    pitch = call(snd, "To Pitch (cc)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 500)
    pp = call([snd, pitch], "To PointProcess (cc)")
    jit = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
    shim = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100
    hnr = call(call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0), "Get mean", 0, 0)
    report = call([snd, pitch, pp], "Voice report", 0, 0, 75, 500, 1.3, 1.6, 0.03, 0.45)
    breaks = 0
    for line in report.splitlines():
        if line.strip().startswith("Number of voice breaks:"):
            breaks = int(line.split(":")[1].split()[0])
    voiced = call(pitch, "Count voiced frames") * 0.01
    return {"jitter": jit, "shimmer": shim, "hnr": hnr, "breaks_s": breaks / max(voiced, 0.05)}


def instability(m: dict) -> float:
    """Índice único: >0 = pior que uma voz limpa típica. Pesos ≈ 1 por 'diferença audível'."""
    return (m["jitter"] - 1.4) / 0.5 + (m["shimmer"] - 7.0) / 2.0 + (15.5 - m["hnr"]) / 1.5 + m["breaks_s"] / 1.0


def per_sentence(voice: str, sentences: list[str], eng: KokoroEngine, speed=0.92):
    out = []
    for s in sentences:
        y = A.trim_silence(eng.synthesize(s, voice, speed), SR)
        m = phonation(y)
        out.append({**m, "idx": instability(m), "dur": len(y) / SR})
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    va, vb = sys.argv[1], sys.argv[2]
    src = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "historias" / "the-letter-from-room-9.md"
    sents = [i.text for i in parse(src.read_text(encoding="utf-8")).items if isinstance(i, Speech)]
    eng = KokoroEngine()
    ra, rb = per_sentence(va, sents, eng), per_sentence(vb, sents, eng)
    rows = sorted(range(len(sents)), key=lambda i: rb[i]["idx"] - ra[i]["idx"], reverse=True)
    print(f"A = {va}   B = {vb}   ({len(sents)} frases)")
    print(f"média índice instabilidade: A={np.mean([r['idx'] for r in ra]):.2f}  B={np.mean([r['idx'] for r in rb]):.2f}")
    print(f"frases onde B é bem pior que A (Δ>2): {sum(1 for i in rows if rb[i]['idx'] - ra[i]['idx'] > 2)}")
    print(f"\n{'Δ':>6} {'A':>6} {'B':>6}  jitB  brkB  frase")
    for i in rows[:12]:
        print(f"{rb[i]['idx'] - ra[i]['idx']:6.2f} {ra[i]['idx']:6.2f} {rb[i]['idx']:6.2f}  "
              f"{rb[i]['jitter']:4.2f}  {rb[i]['breaks_s']:4.2f}  {sents[i][:70]}")
