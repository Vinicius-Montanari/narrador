"""Kokoro-82M: pequeno, muito estável em narração longa, roda rápido na GPU."""

from __future__ import annotations

import numpy as np
import torch

from ..script import strip_emotions
from .base import Engine

VOICES = [
    # id, sotaque, descrição para escolher o tom
    ("af_heart", "US", "quente e suave; a melhor voz do Kokoro"),
    ("af_nicole", "US", "quase sussurrada, íntima (estilo sleep story/ASMR)"),
    ("af_bella", "US", "calorosa, um pouco mais expressiva"),
    ("af_sarah", "US", "clara e serena"),
    ("af_sky", "US", "leve, jovem"),
    ("af_aoede", "US", "macia, contadora de histórias"),
    ("af_kore", "US", "firme e calma"),
    ("af_nova", "US", "neutra, tipo locutora"),
    ("af_river", "US", "grave e tranquila"),
    ("af_jessica", "US", "casual"),
    ("bf_emma", "UK", "britânica, elegante e calma"),
    ("bf_isabella", "UK", "britânica, calorosa"),
    ("bf_alice", "UK", "britânica, séria"),
    ("bf_lily", "UK", "britânica, suave"),
]


class KokoroEngine(Engine):
    name = "kokoro"
    max_chars = 300

    def __init__(self):
        self._pipes: dict = {}
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from kokoro import KModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = KModel(repo_id="hexgrad/Kokoro-82M").to(device).eval()

    def _pipe(self, lang: str):
        from kokoro import KPipeline

        if lang not in self._pipes:
            self._pipes[lang] = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M", model=self._model)
        return self._pipes[lang]

    def unload(self) -> None:
        self._pipes.clear()
        self._model = None

    def voices(self) -> list[dict]:
        return [{"id": v, "accent": a, "description": d} for v, a, d in VOICES]

    def _voice(self, voice: str, pipe):
        """'af_heart' | 'af_heart,af_nicole' (média) | 'af_aoede:0.65,bf_alice:0.35' (pesos)."""
        if ":" not in voice:
            return voice
        pack, total = None, 0.0
        for part in voice.split(","):
            name, w = part.split(":")
            v = pipe.load_single_voice(name.strip()) * float(w)
            pack = v if pack is None else pack + v
            total += float(w)
        return pack / total

    def synthesize(self, text, voice, speed=1.0, temperature=0.6, seed=None, **extra):
        self.load()
        # Sotaque (pronúncia) vem da 1ª voz da mistura.
        lang = "b" if voice.split(",")[0].strip().startswith("b") else "a"
        pipe = self._pipe(lang)
        parts = []
        with torch.inference_mode():
            for result in pipe(strip_emotions(text), voice=self._voice(voice, pipe), speed=speed,
                               split_pattern=None):
                if result.audio is not None:
                    parts.append(result.audio.detach().cpu().numpy())
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts).astype(np.float32)
