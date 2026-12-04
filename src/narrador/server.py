"""Servidor local do estúdio (FastAPI). Mantém os modelos na GPU e serve a interface web.

Rode com:  .venv\\Scripts\\narrador-server   (ou o atalho "Iniciar Estudio.bat")
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, studio

app = FastAPI(title="Narrador — estúdio de narração")
STUDIO = studio.Studio()
STATIC = Path(__file__).parent / "static"


class NarrateReq(BaseModel):
    story: str
    engine: str | None = None
    voice: str | None = None
    speed: float | None = None
    temperature: float | None = None
    exaggeration: float | None = None
    cfg_weight: float | None = None
    music: str | None = None
    music_db: float | None = None
    verify: bool | None = None
    hq: bool | None = None
    target_lufs: float | None = None
    sentence_gap: float | None = None
    paragraph_gap: float | None = None
    title: str | None = None


class PreviewReq(BaseModel):
    text: str
    engine: str | None = None
    voice: str | None = None
    speed: float | None = None
    temperature: float | None = None
    exaggeration: float | None = None
    cfg_weight: float | None = None
    sentence_gap: float | None = None
    paragraph_gap: float | None = None
    verify: bool | None = None
    hq: bool | None = None


class StoryBody(BaseModel):
    content: str


class RegenReq(BaseModel):
    story: str
    segments: list[int]


def _url(path: str) -> str:
    try:
        rel = Path(path).resolve().relative_to(config.OUTPUT_DIR.resolve())
        return "/arquivos/" + rel.as_posix()
    except ValueError:
        return ""


def _with_urls(d: dict) -> dict:
    out = dict(d)
    if out.get("outputs"):
        out["urls"] = {k: _url(v) for k, v in out["outputs"].items() if isinstance(v, str)}
    return out


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    return {
        "ok": True,
        "pid": os.getpid(),
        "loaded_engines": list(studio._loaded),
        "busy": STUDIO.busy(),
        "vram": studio.vram(),
        "queue": [j.id for j in STUDIO.jobs.values() if j.status in ("queued", "running")],
        "dirs": {"historias": str(config.STORIES_DIR), "saida": str(config.OUTPUT_DIR),
                 "musica": str(config.MUSIC_DIR)},
        "defaults": config.DEFAULTS,
    }


@app.get("/api/voices")
def voices():
    return studio.all_voices()


@app.post("/api/preview")
def preview(req: PreviewReq):
    try:
        res = STUDIO.preview(req.text, **req.model_dump(exclude={"text"}))
    except studio.BusyError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**res, "urls": {k: _url(v) for k, v in res.items() if isinstance(v, str)}}


@app.post("/api/jobs")
def narrate(req: NarrateReq):
    try:
        job = STUDIO.submit(**req.model_dump())
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return job.public()


@app.post("/api/regenerate")
def regenerate(req: RegenReq):
    try:
        return STUDIO.regenerate(req.story, req.segments).public()
    except (FileNotFoundError, IndexError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/jobs")
def jobs():
    return [_with_urls(j.public()) for j in sorted(STUDIO.jobs.values(), key=lambda j: -j.created)]


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in STUDIO.jobs:
        raise HTTPException(404, "trabalho não encontrado")
    return _with_urls(STUDIO.jobs[job_id].public())


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    if job_id not in STUDIO.jobs:
        raise HTTPException(404, "trabalho não encontrado")
    return STUDIO.cancel(job_id).public()


@app.post("/api/unload")
def unload():
    if not studio.gpu_lock.acquire(timeout=3):
        raise HTTPException(409, "há uma narração em andamento")
    try:
        studio.unload_all()
    finally:
        studio.gpu_lock.release()
    return {"ok": True, "vram": studio.vram()}


@app.get("/api/stories")
def stories():
    out = []
    for p in sorted(config.STORIES_DIR.glob("*.md"), key=lambda p: -p.stat().st_mtime):
        from .script import parse

        sc = parse(p.read_text(encoding="utf-8"))
        rendered = (config.OUTPUT_DIR / studio.slugify(p.stem) / f"{studio.slugify(p.stem)}.mp3")
        out.append({
            "name": p.stem, "title": sc.meta.get("title", p.stem), "chars": sc.char_count,
            "est_minutes": round(sc.char_count / 14.5 / 60, 1),
            "rendered": _url(str(rendered)) if rendered.exists() else None,
        })
    return out


@app.get("/api/stories/{name}")
def story_get(name: str):
    p = config.STORIES_DIR / f"{name}.md"
    if not p.exists():
        raise HTTPException(404, "história não encontrada")
    return {"name": name, "content": p.read_text(encoding="utf-8")}


@app.put("/api/stories/{name}")
def story_put(name: str, body: StoryBody):
    safe = studio.slugify(name)
    (config.STORIES_DIR / f"{safe}.md").write_text(body.content, encoding="utf-8")
    return {"name": safe}


@app.get("/api/music")
def music():
    exts = {".wav", ".mp3", ".ogg", ".flac"}
    return [p.name for p in sorted(config.MUSIC_DIR.iterdir()) if p.suffix.lower() in exts]


app.mount("/arquivos", StaticFiles(directory=str(config.OUTPUT_DIR)), name="arquivos")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def main():
    import uvicorn

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(f"Narrador rodando em {config.BASE_URL}", flush=True)
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning")


if __name__ == "__main__":
    main()
