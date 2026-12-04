"""Chatterbox (Resemble AI, MIT): copia o timbre de um áudio de referência em vozes/.

Roda num processo separado (venv próprio em motores/chatterbox). Parâmetros extras:
  exaggeration (0.25 calmo … 0.7 dramático) e cfg_weight (menor = fala mais lenta e pausada).
Use só referências que você tem direito de usar (vozes sintéticas do Kokoro, gravações com consentimento).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import soundfile as sf

from .. import config
from .base import Engine
from .chatterbox_client import ChatterboxProcess

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg"}


class ChatterboxEngine(Engine):
    name = "chatterbox"
    max_chars = 260

    def __init__(self):
        self.proc = ChatterboxProcess()

    def load(self) -> None:
        self.proc.start()

    def unload(self) -> None:
        self.proc.stop()

    def voices(self) -> list[dict]:
        out = []
        for p in sorted(config.VOICES_DIR.iterdir()):
            if p.suffix.lower() in AUDIO_EXT:
                desc_file = p.with_suffix(".txt")
                desc = desc_file.read_text(encoding="utf-8").strip() if desc_file.exists() else "referência em vozes/"
                out.append({"id": p.stem, "accent": "", "description": desc})
        return out

    def _ref(self, voice: str) -> str:
        for cand in [config.VOICES_DIR / voice] + [config.VOICES_DIR / f"{voice}{e}" for e in AUDIO_EXT]:
            if cand.is_file():
                return str(cand)
        raise ValueError(f"voz '{voice}' não encontrada em {config.VOICES_DIR}")

    def synthesize(self, text, voice, speed=1.0, temperature=0.8, seed=None, **extra):
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            self.proc.synth_to_file(
                text, self._ref(voice), tmp, seed=seed,
                exaggeration=float(extra.get("exaggeration", 0.45)),
                cfg_weight=float(extra.get("cfg_weight", 0.4)),
                temperature=float(temperature if temperature is not None else 0.8),
            )
            audio, sr = sf.read(tmp, dtype="float32")
        finally:
            os.unlink(tmp)
        if sr != config.SAMPLE_RATE:
            from scipy.signal import resample_poly

            audio = resample_poly(audio, config.SAMPLE_RATE, sr).astype(np.float32)
        return audio
