"""Lê o roteiro (.md) e transforma em uma lista de falas e pausas.

Formato do roteiro:

    ---
    title: The Last Letter
    voice: af_heart
    engine: kokoro
    speed: 0.92
    ---
    # Chapter One            <- título: lido em voz alta, com pausa maior
    Paragraph of narration.  <- frases viram trechos; linha em branco = pausa de parágrafo
    [pause 2.5]              <- pausa explícita em segundos
    ***                      <- quebra de cena (pausa longa)
    % nota interna           <- comentário, não é lido
    She stopped. <sigh>      <- tags de emoção (só o Orpheus usa; o Kokoro ignora)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PAUSE_RE = re.compile(r"^\[\s*pause\s+([\d.]+)\s*s?\s*\]$", re.I)
SECTION_RE = re.compile(r"^(\*\s*){3,}$|^(-\s*){3,}$")
# Quebra depois de . ! ? … (com aspas/parênteses de fechamento), seguido de espaço e maiúscula/aspas.
SENT_RE = re.compile(r"(?<=[.!?…])[\"”’)\]]*\s+(?=[\"“‘(\[A-Z0-9<])")
EMOTION_RE = re.compile(r"<(laugh|chuckle|sigh|cough|sniffle|groan|yawn|gasp)>", re.I)


@dataclass
class Speech:
    text: str
    paragraph: int
    kind: str = "speech"  # speech | heading


@dataclass
class Pause:
    seconds: float
    kind: str = "pause"


@dataclass
class Script:
    meta: dict = field(default_factory=dict)
    items: list = field(default_factory=list)

    @property
    def speeches(self) -> list[Speech]:
        return [i for i in self.items if isinstance(i, (Speech,))]

    @property
    def char_count(self) -> int:
        return sum(len(s.text) for s in self.speeches)


def _front_matter(raw: str) -> tuple[dict, str]:
    lines = raw.lstrip("﻿").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    meta = {}
    for idx in range(1, len(lines)):
        line = lines[idx]
        if line.strip() == "---":
            return meta, "\n".join(lines[idx + 1 :])
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return {}, raw


def split_sentences(text: str, max_chars: int) -> list[str]:
    """Divide em frases e junta frases curtas até max_chars (o TTS fica mais estável assim)."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = [s.strip() for s in SENT_RE.split(text) if s and s.strip()]
    # Frases gigantes: quebra em ; : — ou vírgula.
    pieces: list[str] = []
    for s in sentences:
        while len(s) > max_chars:
            cut = max(s.rfind(sep, 0, max_chars) for sep in ("; ", ": ", " — ", ", "))
            if cut < max_chars * 0.4:
                cut = s.rfind(" ", 0, max_chars)
            if cut <= 0:
                break
            pieces.append(s[: cut + 1].strip())
            s = s[cut + 1 :].strip()
        if s:
            pieces.append(s)
    return pieces


def parse(raw: str, max_chars: int = 240, group_short: bool = False) -> Script:
    meta, body = _front_matter(raw)
    script = Script(meta=meta)
    paragraph = 0
    buffer: list[str] = []

    def flush():
        nonlocal paragraph
        if not buffer:
            return
        text = " ".join(buffer)
        buffer.clear()
        sentences = split_sentences(text, max_chars)
        if group_short:
            grouped: list[str] = []
            for s in sentences:
                if grouped and len(grouped[-1]) + len(s) + 1 <= max_chars and len(s) < 60:
                    grouped[-1] += " " + s
                else:
                    grouped.append(s)
            sentences = grouped
        for s in sentences:
            script.items.append(Speech(s, paragraph))
        script.items.append(Pause(-1.0, "paragraph"))
        paragraph += 1

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("%"):
            continue
        if not stripped:
            flush()
            continue
        if m := PAUSE_RE.match(stripped):
            flush()
            script.items.append(Pause(float(m.group(1)), "pause"))
            continue
        if SECTION_RE.match(stripped):
            flush()
            script.items.append(Pause(-1.0, "section"))
            continue
        if stripped.startswith("#"):
            flush()
            title = stripped.lstrip("#").strip()
            if title:
                script.items.append(Pause(-1.0, "heading"))
                script.items.append(Speech(title, paragraph, "heading"))
                script.items.append(Pause(-1.0, "heading"))
                paragraph += 1
            continue
        buffer.append(stripped)
    flush()

    # Remove pausas duplicadas/encostadas: fica a maior.
    cleaned: list = []
    for item in script.items:
        if isinstance(item, Pause) and cleaned and isinstance(cleaned[-1], Pause):
            prev = cleaned[-1]
            order = {"paragraph": 0, "heading": 1, "section": 2, "pause": 3}
            if order[item.kind] >= order[prev.kind]:
                cleaned[-1] = item
            continue
        cleaned.append(item)
    while cleaned and isinstance(cleaned[0], Pause):
        cleaned.pop(0)
    script.items = cleaned
    return script


def strip_emotions(text: str) -> str:
    return re.sub(r"\s{2,}", " ", EMOTION_RE.sub("", text)).strip()
