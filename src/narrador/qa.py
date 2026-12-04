"""Controle de qualidade: transcreve cada trecho com Whisper e compara com o roteiro.

Pega os defeitos típicos de TTS por LLM (palavra engolida, frase repetida, balbucio).
"""

from __future__ import annotations

import difflib
import re

import numpy as np

from . import config
from .script import strip_emotions

_model = None


def _load():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        _model = WhisperModel(config.WHISPER_MODEL, device="cuda", compute_type="int8_float16")
    return _model


def unload():
    global _model
    _model = None


_NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
        "8": "eight", "9": "nine", "10": "ten", "11": "eleven", "12": "twelve"}


def _norm(text: str) -> str:
    """Compara só as letras: ignora pontuação, espaços ("guest house") e números escritos como dígito."""
    text = strip_emotions(text).lower().replace("’", "'")
    words = [_NUM.get(w, w) for w in re.findall(r"[a-z0-9']+", text)]
    return "".join(words).replace("'", "")


def check(audio: np.ndarray, sr: int, expected: str) -> dict:
    """Retorna score 0..1 de semelhança e a transcrição."""
    from scipy.signal import resample_poly

    model = _load()
    audio16 = resample_poly(audio, 2, 3).astype(np.float32) if sr == 24000 else audio
    segments, _ = model.transcribe(audio16, language="en", beam_size=1, vad_filter=False,
                                   condition_on_previous_text=False)
    heard = " ".join(s.text for s in segments).strip()
    score = difflib.SequenceMatcher(None, _norm(expected), _norm(heard)).ratio()
    return {"score": round(score, 3), "heard": heard}


def duration_ok(audio: np.ndarray, sr: int, text: str) -> bool:
    """Falas muito curtas ou longas demais para o texto indicam falha do modelo."""
    chars = max(1, len(strip_emotions(text)))
    secs_per_char = len(audio) / sr / chars
    return 0.035 <= secs_per_char <= 0.16
