"""Processos-trabalhadores em venvs isolados (Chatterbox, Resemble Enhance), falando JSON por linha."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path

from .. import config


class WorkerProcess:
    def __init__(self, folder: Path, log_name: str):
        self.dir = folder
        self.py = folder / ".venv" / "Scripts" / "python.exe"
        self.log_name = log_name
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.ready: dict = {}

    def start(self):
        if self.proc and self.proc.poll() is None:
            return
        log = open(config.LOG_DIR / self.log_name, "a", encoding="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        self.proc = subprocess.Popen(
            [str(self.py), str(self.dir / "worker.py")], cwd=str(self.dir), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", bufsize=1, creationflags=flags,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
        )
        self.ready = self._read()
        if not self.ready.get("ok"):
            raise RuntimeError(f"{self.dir.name} não iniciou: {self.ready}")

    def _read(self) -> dict:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"o processo {self.dir.name} morreu; veja {config.LOG_DIR / self.log_name}")
            if line.lstrip().startswith("{"):
                return json.loads(line)
            # linha que não é do protocolo: ignora (defesa extra contra prints soltos)

    def request(self, **req) -> dict:
        with self.lock:
            self.start()
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            res = self._read()
        if not res.get("ok"):
            raise RuntimeError(f"{self.dir.name}: {res.get('error')}\n{res.get('trace', '')}")
        return res

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        self.proc = None


class ChatterboxProcess(WorkerProcess):
    def __init__(self):
        super().__init__(config.ROOT / "motores" / "chatterbox", "chatterbox.log")

    @property
    def sr(self) -> int:
        return self.ready.get("sr", 24000)

    def synth_to_file(self, text: str, ref: str, out: str | None = None, **params) -> dict:
        if out is None:
            fd, out = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
        return self.request(text=text, ref=str(Path(ref).resolve()), out=str(Path(out).resolve()), **params)


class EnhanceProcess(WorkerProcess):
    """Resemble Enhance: reconstrói a voz a 44.1 kHz, tirando a aspereza do vocoder do TTS."""

    def __init__(self):
        super().__init__(config.ROOT / "motores" / "enhance", "enhance.log")

    def enhance_file(self, src: str, dst: str, **params) -> dict:
        # O worker roda com cwd em motores/enhance: caminhos sempre absolutos.
        return self.request(**{"in": str(Path(src).resolve()), "out": str(Path(dst).resolve())}, **params)
