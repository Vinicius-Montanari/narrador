"""Avalia o Resemble Enhance nas narrações do Kokoro: melhora a fonação sem mudar a voz?

Uso:  python ferramentas/teste_hq.py arquivo1.wav [arquivo2.wav ...]
Saída: saida/_comparacao/hq/<nome>__tau<t>_lam<l>.mp3 + tabela de métricas.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ferramentas"))

import torch  # noqa: F401,E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import qualidade_voz as Q  # noqa: E402
import voz_metricas as VM  # noqa: E402
from narrador import audio as A  # noqa: E402
from narrador.engines.chatterbox_client import EnhanceProcess  # noqa: E402

OUT = ROOT / "saida" / "_comparacao" / "hq"
OUT.mkdir(parents=True, exist_ok=True)
GRID = list(itertools.product((0.3, 0.5, 0.7), (0.0, 0.1, 0.5)))  # (tau, lambd)


def timbre_shift(a: dict, b: dict) -> float:
    """Quanto a voz mudou: tom, brilho e MFCC (0 = idêntica; >1 = diferença audível)."""
    parts = [abs(a["f0_hz"] - b["f0_hz"]) / 8, abs(a["centroid_hz"] - b["centroid_hz"]) / 200,
             float(np.sqrt(np.mean((np.array(a["mfcc"][1:13]) - np.array(b["mfcc"][1:13])) ** 2)) / 3)]
    return round(float(np.sqrt(np.mean(np.square(parts)))), 3)


def mp3(wav_path: Path, mp3_path: Path):
    y, sr = sf.read(str(wav_path), dtype="float32")
    y = A.loudness_normalize(y, sr, -16.0)
    A.export(y, sr, mp3_path.with_suffix(""))
    mp3_path.with_suffix(".wav").unlink(missing_ok=True)


def main(paths: list[str]):
    sys.stdout.reconfigure(encoding="utf-8")
    enh = EnhanceProcess()
    print(f"{'arquivo':44} jitter  shimmer  hnr    breaks/s  mudança_voz  gerou_s")
    for p in paths:
        p = Path(p)
        base_q, base_v = Q.measure(str(p)), VM.analyze(str(p))
        print(f"{p.stem + ' (original)':44} {base_q['jitter_%']:6.3f}  {base_q['shimmer_%']:6.3f}  "
              f"{base_q['hnr_db']:5.2f}  {base_q['breaks_per_s']:7.3f}  {'-':>11}", flush=True)
        mp3(p, OUT / f"{p.stem}__original.mp3")
        for tau, lam in GRID:
            dst = OUT / f"{p.stem}__tau{tau}_lam{lam}.wav"
            info = enh.enhance_file(str(p), str(dst), mode="enhance", nfe=64, tau=tau, lambd=lam)
            q, v = Q.measure(str(dst)), VM.analyze(str(dst))
            print(f"{dst.stem:44} {q['jitter_%']:6.3f}  {q['shimmer_%']:6.3f}  {q['hnr_db']:5.2f}  "
                  f"{q['breaks_per_s']:7.3f}  {timbre_shift(v, base_v):11.3f}  {info['seconds']:6.1f}", flush=True)
            mp3(dst, dst.with_suffix(".mp3"))
    enh.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
