"""MCP do estúdio: deixa o Claude operar o servidor local de narração.

O MCP é só um cliente leve: os modelos ficam no servidor HTTP (que sobrevive a reinícios do
Claude). Se o servidor não estiver no ar, o MCP o inicia em segundo plano.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time

import httpx
from mcp.server import MCPServer

from . import config

INSTRUCTIONS = (
    "Estúdio de narração local de histórias (inglês). Roda TTS na GPU local. "
    "Fluxo: escreva o roteiro em historias/<nome>.md (com o Write normal), teste a voz com preview, "
    "depois narrate(story='<nome>') e acompanhe com job_status (narrações longas levam minutos). "
    "Formato do roteiro: front matter opcional (---\\ntitle: ...\\nvoice: ...\\nengine: ...\\nspeed: ...\\n---), "
    "linha em branco = pausa de parágrafo, '# Título' é lido com pausa maior, '[pause 2.5]' pausa explícita, "
    "'***' quebra de cena, linhas começando com '%' são notas não lidas. "
    "Motores: 'kokoro' (padrão, voz 'af_heart:0.65,af_nicole:0.2,af_aoede:0.15' speed 0.92, "
    "escolhida de ouvido; omita voice/engine para usar o padrão; estável e rápido),'chatterbox' (alternativa; copia o timbre de um "
    "áudio em vozes/, ex. voice='narradora'; exaggeration 0.25 calmo…0.7 dramático, cfg_weight menor = mais "
    "pausado; NUNCA use como referência voz de pessoa real sem autorização nem saída de serviços como "
    "ElevenLabs) e 'orpheus' (lento e instável numa GPU de 10 GB; evite). hq=True pós-processa com Resemble "
    "Enhance (44.1 kHz). Mudanças de voz devem ser validadas de ouvido, não só por métrica. "
    "Use verify=True para checar cada "
    "trecho com Whisper e refazer os ruins; trechos suspeitos voltam em 'flagged' e podem ser refeitos com "
    "regenerate. Saída em saida/<nome>/ (.mp3, .wav, .srt, .json). Trilhas de fundo ficam em musica/ "
    "(o MCP audiocraft pode gerar uma; chame unload_models aqui antes, para liberar a VRAM)."
)

mcp = MCPServer("narrador", instructions=INSTRUCTIONS)
logging.getLogger("httpx").setLevel(logging.WARNING)


def _ensure_server(timeout: float = 90.0) -> None:
    try:
        httpx.get(f"{config.BASE_URL}/api/status", timeout=2).raise_for_status()
        return
    except httpx.HTTPError:
        pass
    log = open(config.LOG_DIR / "servidor.log", "a", encoding="utf-8")
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    subprocess.Popen([sys.executable, "-m", "narrador.server"], cwd=str(config.ROOT), stdout=log, stderr=log,
                     stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(1.5)
        try:
            httpx.get(f"{config.BASE_URL}/api/status", timeout=2).raise_for_status()
            return
        except httpx.HTTPError:
            continue
    raise RuntimeError(f"o servidor do narrador não subiu; veja {config.LOG_DIR / 'servidor.log'}")


def _call(method: str, path: str, timeout: float = 60.0, **kw):
    _ensure_server()
    r = httpx.request(method, f"{config.BASE_URL}{path}", timeout=timeout, **kw)
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text
        raise RuntimeError(f"{r.status_code}: {detail}")
    return r.json()


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


@mcp.tool()
def status() -> dict:
    """Estado do estúdio: motores carregados, uso de VRAM, fila de narrações e pastas."""
    return _call("GET", "/api/status")


@mcp.tool()
def list_voices() -> dict:
    """Lista as vozes de cada motor, com descrição do tom."""
    return _call("GET", "/api/voices")


@mcp.tool()
def list_stories() -> list:
    """Lista os roteiros em historias/, com duração estimada e se já foram narrados."""
    return _call("GET", "/api/stories")


@mcp.tool()
def list_music() -> list:
    """Lista as trilhas de fundo disponíveis em musica/."""
    return _call("GET", "/api/music")


@mcp.tool()
def preview(text: str, engine: str | None = None, voice: str | None = None, speed: float | None = None,
            temperature: float | None = None, exaggeration: float | None = None, cfg_weight: float | None = None,
            sentence_gap: float | None = None, verify: bool | None = None, hq: bool | None = None) -> dict:
    """Gera uma prévia curta (algumas frases) para testar voz, motor e ritmo. Volta o caminho do .mp3.

    engine: 'chatterbox', 'kokoro' ou 'orpheus'. voice: 'narradora' (arquivo em vozes/), 'af_heart',
    'af_aoede:0.65,bf_alice:0.35'... speed: só Kokoro/Orpheus (narração calma ~0.9).
    exaggeration/cfg_weight: só Chatterbox. sentence_gap: pausa entre frases em segundos.
    hq: pós-processa com Resemble Enhance (44.1 kHz, menos aspereza de vocoder).
    """
    return _call("POST", "/api/preview", timeout=600,
                 json=_clean(dict(text=text, engine=engine, voice=voice, speed=speed, temperature=temperature,
                                  exaggeration=exaggeration, cfg_weight=cfg_weight, sentence_gap=sentence_gap,
                                  verify=verify, hq=hq)))


@mcp.tool()
def narrate(story: str, engine: str | None = None, voice: str | None = None, speed: float | None = None,
            temperature: float | None = None, exaggeration: float | None = None, cfg_weight: float | None = None,
            music: str | None = None, music_db: float | None = None,
            verify: bool | None = None, hq: bool | None = None, target_lufs: float | None = None) -> dict:
    """Coloca uma história na fila de narração e volta o id do trabalho (acompanhe com job_status).

    story: nome do arquivo em historias/ (sem .md), um caminho, ou o próprio texto do roteiro.
    Parâmetros omitidos vêm do front matter do roteiro e depois dos padrões do estúdio.
    music: nome de arquivo em musica/; music_db: nível da trilha (-30 bem baixa … -20 presente).
    Trechos já gerados com as mesmas configurações vêm do cache, então re-narrar após editar é rápido.
    """
    return _call("POST", "/api/jobs", json=_clean(dict(
        story=story, engine=engine, voice=voice, speed=speed, temperature=temperature,
        exaggeration=exaggeration, cfg_weight=cfg_weight, music=music,
        music_db=music_db, verify=verify, hq=hq, target_lufs=target_lufs)))


@mcp.tool()
def job_status(job_id: str | None = None) -> dict | list:
    """Progresso de um trabalho (ou de todos, se job_id for omitido): status, %, ETA, arquivos e trechos suspeitos."""
    if job_id:
        return _call("GET", f"/api/jobs/{job_id}")
    return [
        {k: j.get(k) for k in ("id", "story_name", "status", "progress", "eta_seconds", "message")}
        for j in _call("GET", "/api/jobs")
    ]


@mcp.tool()
def wait_for_job(job_id: str, max_seconds: int = 240) -> dict:
    """Espera um trabalho terminar (até max_seconds, no máximo 540) e devolve o estado final ou o atual."""
    deadline = time.time() + min(max_seconds, 540)
    while True:
        j = _call("GET", f"/api/jobs/{job_id}")
        if j["status"] in ("done", "error", "canceled") or time.time() > deadline:
            return j
        time.sleep(5)


@mcp.tool()
def regenerate(story: str, segments: list[int]) -> dict:
    """Refaz só os trechos indicados (índices do manifest/flagged) de uma história já narrada e remonta o áudio."""
    return _call("POST", "/api/regenerate", json={"story": story, "segments": segments})


@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """Cancela uma narração na fila ou em andamento."""
    return _call("POST", f"/api/jobs/{job_id}/cancel")


@mcp.tool()
def unload_models() -> dict:
    """Libera a VRAM (descarrega Kokoro/Orpheus/Whisper), ex.: antes de usar o audiocraft ou o Blender."""
    return _call("POST", "/api/unload")


def main():
    mcp.run()


if __name__ == "__main__":
    main()
