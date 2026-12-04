"""Núcleo do estúdio: gerencia os motores na GPU e executa os trabalhos de narração."""

from __future__ import annotations

import gc
import hashlib
import json
import queue
import random
import re
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import audio as A
from . import config, qa
from .engines.chatterbox_engine import ChatterboxEngine
from .engines.kokoro_engine import KokoroEngine
from .engines.orpheus_engine import OrpheusEngine
from .script import Pause, Speech, parse

ENGINES = {"chatterbox": ChatterboxEngine, "kokoro": KokoroEngine, "orpheus": OrpheusEngine}
KOKORO_PREFIX = ("af_", "bf_", "am_", "bm_")

gpu_lock = threading.RLock()
_loaded: dict = {}


def get_engine(name: str):
    if name not in ENGINES:
        raise ValueError(f"motor desconhecido: {name} (use {', '.join(ENGINES)})")
    if name not in _loaded:
        # Só um motor por vez: cabe numa GPU de 10 GB.
        unload_all(keep_whisper=True)
        _loaded[name] = ENGINES[name]()
    eng = _loaded[name]
    eng.load()
    return eng


_enhancer = None


def enhance_audio(audio: np.ndarray, sr: int, tau: float = 0.5, lambd: float = 0.1) -> tuple[np.ndarray, int]:
    """Passa a narração inteira pelo Resemble Enhance (processo isolado). Devolve (áudio, 44100)."""
    global _enhancer
    import tempfile

    from .engines.chatterbox_client import EnhanceProcess

    if _enhancer is None:
        _enhancer = EnhanceProcess()
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        sf.write(str(src), audio, sr)
        _enhancer.enhance_file(str(src), str(dst), mode="enhance", nfe=64, tau=tau, lambd=lambd)
        out, osr = sf.read(str(dst), dtype="float32")
    return out, osr


def unload_all(keep_whisper: bool = False):
    global _enhancer
    for eng in _loaded.values():
        eng.unload()
    _loaded.clear()
    if _enhancer is not None:
        _enhancer.stop()
        _enhancer = None
    if not keep_whisper:
        qa.unload()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def vram() -> dict:
    if not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info()
    return {"used_gb": round((total - free) / 1e9, 2), "total_gb": round(total / 1e9, 2)}


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:60] or "historia"


def resolve_story(story: str) -> tuple[str, str]:
    """Aceita nome de arquivo em historias/, caminho absoluto ou o texto do roteiro em si."""
    if "\n" not in story and len(story) < 300:
        for cand in (Path(story), config.STORIES_DIR / story, config.STORIES_DIR / f"{story}.md"):
            if cand.is_file():
                return cand.read_text(encoding="utf-8"), cand.stem
    return story, ""


def resolve_music(music: str | None) -> Path | None:
    if not music:
        return None
    for cand in (Path(music), config.MUSIC_DIR / music):
        if cand.is_file():
            return cand
    matches = sorted(config.MUSIC_DIR.glob(f"{music}*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"trilha não encontrada: {music} (coloque em {config.MUSIC_DIR})")


def settings_for(meta: dict, overrides: dict) -> dict:
    s = dict(config.DEFAULTS)
    for src in (meta, {k: v for k, v in overrides.items() if v is not None}):
        for k, v in src.items():
            if k in s and v not in ("", None):
                base = config.DEFAULTS[k]
                if isinstance(base, bool):
                    s[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "sim")
                elif isinstance(base, float):
                    s[k] = float(v)
                else:
                    s[k] = v
            elif k == "music":
                s["music"] = v
    kokoro_voice = s["voice"].startswith(KOKORO_PREFIX)
    if s["engine"] == "orpheus" and kokoro_voice:
        s["voice"] = "tara"
    if s["engine"] == "kokoro" and not kokoro_voice:
        s["voice"] = "af_heart"
    if s["engine"] == "chatterbox" and kokoro_voice:
        s["voice"] = "narradora"
    return s


def synth_line(text: str, s: dict, cache_dir: Path | None, verify: bool, attempts: int = 3) -> dict:
    """Gera uma fala com cache em disco e, se pedido, verificação por Whisper com novas tentativas."""
    params = [s["engine"], s["voice"], s["speed"], s["temperature"], text]
    if s["engine"] == "chatterbox":
        ref = config.VOICES_DIR / f"{s['voice']}.wav"
        params += [s["exaggeration"], s["cfg_weight"], ref.stat().st_mtime if ref.exists() else 0]
    key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    cached = cache_dir / f"{key}.wav" if cache_dir else None
    if cached and cached.exists():
        meta_path = cached.with_suffix(".json")
        info = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if not verify or info.get("score") is not None:
            audio, _ = sf.read(str(cached), dtype="float32")
            return {"audio": audio, "cached": True, "key": key, **info}

    eng = get_engine(s["engine"])
    best = None
    tries = attempts if (verify or s["engine"] != "kokoro") else 1
    for attempt in range(tries):
        try:
            raw = eng.synthesize(text, s["voice"], s["speed"], s["temperature"],
                                 seed=random.randrange(2**31),  # semente nova: refazer gera outra leitura
                                 exaggeration=s["exaggeration"], cfg_weight=s["cfg_weight"])
        except ValueError:
            continue
        clip = A.fade(A.trim_silence(raw, config.SAMPLE_RATE), config.SAMPLE_RATE)
        result = {"audio": clip, "score": None, "heard": None, "attempts": attempt + 1}
        dur_ok = qa.duration_ok(clip, config.SAMPLE_RATE, text)
        if verify:
            result.update(qa.check(clip, config.SAMPLE_RATE, text))
            result["attempts"] = attempt + 1
            quality = result["score"] - (0 if dur_ok else 0.5)
        else:
            quality = 1.0 if dur_ok else 0.0
        if best is None or quality > best[0]:
            best = (quality, result)
        if quality >= 0.88:
            break
    if best is None:
        raise RuntimeError(f"o motor falhou em todas as tentativas: {text[:60]}")
    result = best[1]
    result["key"] = key
    if cached:
        cache_dir.mkdir(parents=True, exist_ok=True)
        sf.write(str(cached), result["audio"], config.SAMPLE_RATE)
        cached.with_suffix(".json").write_text(json.dumps(
            {k: result[k] for k in ("score", "heard", "attempts")}))
    result["cached"] = False
    return result


GROUP_MAX_CHARS = 360  # Kokoro aceita ~510 fonemas por chamada; folga para não truncar


def _paragraph_group(items: list, start: int) -> list[int]:
    """Índices das falas consecutivas do mesmo parágrafo (sem pausa entre elas) a partir de start."""
    first = items[start]
    group, chars = [], 0
    i = start
    while i < len(items):
        it = items[i]
        if not (isinstance(it, Speech) and it.kind == "speech" and it.paragraph == first.paragraph):
            break
        if group and chars + len(it.text) > GROUP_MAX_CHARS:
            break
        group.append(i)
        chars += len(it.text) + 1
        i += 1
    return group


def split_at_boundaries(y: np.ndarray, texts: list[str], sr: int) -> list[np.ndarray] | None:
    """Corta o áudio de um parágrafo nas pausas entre frases.

    Para cada fronteira, escolhe o silêncio mais próximo de onde a frase deveria terminar (proporcional
    ao número de caracteres), preferindo silêncios mais longos (fim de frase > vírgula). Devolve None
    se alguma fronteira não for encontrada com segurança — aí o chamador volta ao modo frase a frase.
    """
    hop = sr // 100
    n = len(y) // hop
    if n < 10:
        return None
    db = 20 * np.log10(np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
    silent = db < db.max() - 38
    loud = np.where(~silent)[0]
    if loud.size == 0:
        return None
    s0, s1 = loud[0], loud[-1]
    d = np.diff(np.concatenate([[0], silent[s0:s1].astype(int), [0]]))
    runs = [(a + s0, b + s0) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if b - a >= 6]
    lens = [len(t) + 4 for t in texts]  # +4: a pausa de fim de frase "vale" alguns caracteres
    cuts, prev = [], s0
    for k in range(1, len(texts)):
        # Estimativa recomeça do corte anterior (o erro não acumula ao longo do parágrafo).
        sent_dur = (s1 - prev) * lens[k - 1] / sum(lens[k - 1:])
        expected = prev + sent_dur
        tol = max(40, 0.6 * sent_dur)  # mínimo de 0,4 s: frases de uma palavra têm duração imprevisível
        cands = [(abs((a + b) / 2 - expected) - 1.5 * (b - a), a, b) for a, b in runs
                 if a > prev + 8 and b < s1 and abs((a + b) / 2 - expected) <= tol]
        if not cands:
            return None
        _, a, b = min(cands)
        cuts.append((a + b) // 2)
        prev = b
    edges = [0] + [c * hop for c in cuts] + [len(y)]
    return [y[edges[i]: edges[i + 1]] for i in range(len(texts))]


def synth_group(texts: list[str], s: dict, cache_dir: Path | None, verify: bool) -> list[dict] | None:
    """Gera várias frases de um parágrafo numa chamada só (o contexto estabiliza a voz do Kokoro:
    ~12% menos instabilidade medida no Praat) e corta de volta em frases. None = usar frase a frase."""
    key = hashlib.sha1(json.dumps([s["engine"], s["voice"], s["speed"], "grupo", texts]).encode()).hexdigest()[:16]
    files = [cache_dir / f"{key}_{j}.wav" for j in range(len(texts))] if cache_dir else None
    if files and all(f.exists() for f in files):
        out = []
        for j, f in enumerate(files):
            meta = f.with_suffix(".json")
            info = json.loads(meta.read_text()) if meta.exists() else {}
            if verify and info.get("score") is None:
                out = None
                break
            audio, _ = sf.read(str(f), dtype="float32")
            out.append({"audio": audio, "key": f"{key}_{j}", "cached": True, **info})
        if out:
            return out

    eng = get_engine(s["engine"])
    raw = eng.synthesize(" ".join(texts), s["voice"], s["speed"], s["temperature"])
    parts = split_at_boundaries(raw, texts, config.SAMPLE_RATE)
    if parts is None:
        return None
    out = []
    for j, (text, part) in enumerate(zip(texts, parts)):
        clip = A.fade(A.trim_silence(part, config.SAMPLE_RATE), config.SAMPLE_RATE)
        res = {"audio": clip, "score": None, "heard": None, "attempts": 1, "key": f"{key}_{j}", "cached": False}
        if verify:
            res.update(qa.check(clip, config.SAMPLE_RATE, text))
            if res["score"] < 0.8:
                # corte ou leitura ruim nesta frase: refaz só ela, isolada
                single = synth_line(text, s, cache_dir, verify)
                if (single.get("score") or 0) > res["score"]:
                    res = {**single, "key": f"{key}_{j}", "cached": False}
        if files:
            cache_dir.mkdir(parents=True, exist_ok=True)
            sf.write(str(files[j]), res["audio"], config.SAMPLE_RATE)
            files[j].with_suffix(".json").write_text(json.dumps(
                {k: res.get(k) for k in ("score", "heard", "attempts")}))
        out.append(res)
    return out


@dataclass
class Job:
    id: str
    story_name: str
    settings: dict
    raw: str
    status: str = "queued"  # queued | running | done | error | canceled
    progress: float = 0.0
    message: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    eta_seconds: float | None = None
    outputs: dict = field(default_factory=dict)
    flagged: list = field(default_factory=list)
    error: str | None = None
    cancel: bool = False

    def public(self) -> dict:
        d = asdict(self)
        d.pop("raw")
        d.pop("cancel")
        return d


class Studio:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- API pública ----
    def submit(self, story: str, **overrides) -> Job:
        raw, name = resolve_story(story)
        script = parse(raw)
        title = overrides.pop("title", None) or script.meta.get("title") or name or "historia"
        s = settings_for(script.meta, overrides)
        if s.get("music"):
            resolve_music(s["music"])  # falha cedo se não existir
        job = Job(id=uuid.uuid4().hex[:8], story_name=name or slugify(title), settings=s, raw=raw)
        job.settings["title"] = title
        self.jobs[job.id] = job
        self.q.put(job.id)
        return job

    def preview(self, text: str, **overrides) -> dict:
        script = parse(text)
        s = settings_for(script.meta, overrides)
        if not gpu_lock.acquire(timeout=3):
            raise BusyError("há uma narração em andamento; a prévia fica disponível quando ela terminar")
        try:
            return self._render(script, s, out_dir=config.OUTPUT_DIR / "_previas",
                                base_name=f"previa-{s['engine']}-{slugify(s['voice'])}-{int(time.time())}",
                                cache_dir=None)
        finally:
            gpu_lock.release()

    def busy(self) -> bool:
        return any(j.status == "running" for j in self.jobs.values())

    def cancel(self, job_id: str) -> Job:
        job = self.jobs[job_id]
        job.cancel = True
        if job.status == "queued":
            job.status = "canceled"
        return job

    # ---- execução ----
    def _worker(self):
        while True:
            job = self.jobs.get(self.q.get())
            if not job or job.status == "canceled":
                continue
            job.status, job.started = "running", time.time()
            try:
                with gpu_lock:
                    out_dir = config.OUTPUT_DIR / slugify(job.story_name)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "roteiro.md").write_text(job.raw, encoding="utf-8")
                    result = self._render(parse(job.raw), job.settings, out_dir, slugify(job.story_name),
                                          out_dir / "cache", job)
                job.outputs = result
                job.flagged = result.get("flagged", [])
                job.status, job.progress = "done", 1.0
                job.message = f"pronto: {result['duration_min']} min de áudio"
            except _Canceled:
                job.status, job.message = "canceled", "cancelado"
            except Exception as exc:  # noqa: BLE001
                job.status, job.error = "error", f"{exc}\n{traceback.format_exc()[-1500:]}"
            finally:
                job.finished = time.time()

    def _render(self, script, s: dict, out_dir: Path, base_name: str, cache_dir: Path | None,
                job: Job | None = None) -> dict:
        eng_cls = ENGINES[s["engine"]]
        script = parse_with_engine(script, eng_cls)
        sr = config.SAMPLE_RATE
        total_chars = max(1, script.char_count)
        done_chars = 0
        t0 = time.time()
        pieces: list[np.ndarray] = []
        segments: list[dict] = []
        flagged: list[dict] = []
        cursor = 0.0
        gaps = {"paragraph": s["paragraph_gap"], "heading": s["heading_gap"], "section": s["section_gap"]}
        items = script.items
        prefetched: dict[int, dict] = {}  # falas já geradas junto com o parágrafo inteiro
        for idx, item in enumerate(items):
            if job and job.cancel:
                raise _Canceled()
            if isinstance(item, Pause):
                sec = item.seconds if item.kind == "pause" else gaps[item.kind]
                pieces.append(A.silence(sec, sr))
                cursor += sec
                continue
            assert isinstance(item, Speech)
            if job:
                job.message = f"trecho {len(segments) + 1}: {item.text[:70]}"
            if idx not in prefetched and s.get("paragraph_mode") and eng_cls.name == "kokoro":
                group = _paragraph_group(items, idx)
                if len(group) >= 2:
                    results = synth_group([items[i].text for i in group], s, cache_dir, s["verify"])
                    if results:
                        prefetched.update(zip(group, results))
            r = prefetched.pop(idx, None) or synth_line(item.text, s, cache_dir, s["verify"])
            clip = r["audio"]
            seg = {"index": len(segments), "text": item.text, "start": round(cursor, 3),
                   "end": round(cursor + len(clip) / sr, 3), "key": r["key"],
                   "score": r.get("score"), "heard": r.get("heard")}
            segments.append(seg)
            if r.get("score") is not None and r["score"] < 0.8:
                flagged.append(seg)
            pieces.append(clip)
            cursor += len(clip) / sr
            nxt = items[idx + 1] if idx + 1 < len(items) else None
            if isinstance(nxt, Speech):
                pieces.append(A.silence(s["sentence_gap"], sr))
                cursor += s["sentence_gap"]
            done_chars += len(item.text)
            if job:
                job.progress = round(done_chars / total_chars, 4)
                rate = (time.time() - t0) / done_chars
                job.eta_seconds = round(rate * (total_chars - done_chars))

        voice = np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)
        if s.get("hq"):
            if job:
                job.message = "pós-processamento HQ (Resemble Enhance)…"
            voice, sr = enhance_audio(voice, sr, tau=s["hq_tau"], lambd=s["hq_lambd"])
        voice = A.master(voice, sr, s["target_lufs"])
        offset = 0.0
        music = resolve_music(s.get("music"))
        if music:
            lead = 3.0
            mixed = A.mix_music(voice, sr, music, s["music_db"], lead_in=lead)
            voice = A.master(mixed, sr, s["target_lufs"])
            offset = lead
        for seg in segments:
            seg["start"] = round(seg["start"] + offset, 3)
            seg["end"] = round(seg["end"] + offset, 3)

        files = A.export(voice, sr, out_dir / base_name)
        files["srt"] = A.write_srt(segments, out_dir / f"{base_name}.srt")
        manifest = {
            "title": s.get("title"), "settings": {k: v for k, v in s.items()}, "segments": segments,
            "flagged": flagged, "duration_min": round(len(voice) / sr / 60, 2),
            "render_seconds": round(time.time() - t0, 1),
        }
        (out_dir / f"{base_name}.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
        files["manifest"] = str(out_dir / f"{base_name}.json")
        return {**files, "duration_min": manifest["duration_min"], "flagged": flagged,
                "render_seconds": manifest["render_seconds"], "segments": len(segments)}

    def regenerate(self, story_name: str, indexes: list[int]) -> Job:
        """Apaga do cache os trechos indicados e renderiza a história de novo (o resto vem do cache)."""
        slug = slugify(story_name)
        out_dir = config.OUTPUT_DIR / slug
        manifest_path = out_dir / f"{slug}.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"essa história ainda não foi narrada: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for i in indexes:
            key = manifest["segments"][i]["key"]
            for ext in (".wav", ".json"):
                (out_dir / "cache" / f"{key}{ext}").unlink(missing_ok=True)
        raw, name = resolve_story(story_name)
        if not name:
            raw = (out_dir / "roteiro.md").read_text(encoding="utf-8")
        settings = dict(manifest["settings"])
        job = Job(id=uuid.uuid4().hex[:8], story_name=name or story_name, settings=settings, raw=raw)
        self.jobs[job.id] = job
        self.q.put(job.id)
        return job


class _Canceled(Exception):
    pass


class BusyError(RuntimeError):
    pass


def _merge_short(items: list, min_chars: int = 16) -> list:
    """Falas de 1–2 palavras ("Slow.", "A knock.") saem instáveis em TTS autoregressivo.
    Junta com a frase vizinha do mesmo parágrafo; a pontuação mantém a pausa dramática."""
    out: list = []
    pending = ""
    for it in items:
        if isinstance(it, Speech) and it.kind == "speech" and len(it.text) < min_chars:
            prev = out[-1] if out else None
            if isinstance(prev, Speech) and prev.kind == "speech" and prev.paragraph == it.paragraph \
                    and len(prev.text) < 200:
                prev.text = f"{prev.text} {it.text}"
            else:
                pending = f"{pending} {it.text}".strip()
            continue
        if pending and isinstance(it, Speech) and it.kind == "speech":
            it = Speech(f"{pending} {it.text}", it.paragraph, it.kind)
            pending = ""
        elif pending:
            out.append(Speech(pending, -1))
            pending = ""
        out.append(it)
    if pending:
        out.append(Speech(pending, -1))
    return out


def parse_with_engine(script, eng_cls):
    """Re-divide o roteiro respeitando o tamanho máximo de trecho do motor."""
    if eng_cls.name == "chatterbox":
        script.items = _merge_short(script.items)
    if all(len(sp.text) <= eng_cls.max_chars for sp in script.speeches):
        return script
    from .script import split_sentences

    items = []
    for it in script.items:
        if isinstance(it, Speech) and len(it.text) > eng_cls.max_chars:
            items += [Speech(t, it.paragraph, it.kind) for t in split_sentences(it.text, eng_cls.max_chars)]
        else:
            items.append(it)
    script.items = items
    return script


def all_voices() -> dict:
    return {name: cls().voices() for name, cls in ENGINES.items()}
