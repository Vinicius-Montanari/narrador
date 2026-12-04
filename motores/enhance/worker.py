"""Processo persistente do Resemble Enhance. JSON por linha no stdin/stdout.

Pedido:   {"in": "voz.wav", "out": "voz_hq.wav", "mode": "enhance", "nfe": 64, "lambd": 0.1, "tau": 0.5}
          mode "denoise" só limpa ruído (rápido, não muda a voz); "enhance" reconstrói a forma de onda a
          44.1 kHz (remove aspereza de vocoder e devolve os agudos). lambd = quanto denoise aplicar antes
          (0 = nenhum), tau = "temperatura" da reconstrução (menor = mais fiel ao original).
Resposta: {"ok": true, "out": "...", "sr": 44100, "seconds": 3.2}
"""

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "stubs"))  # deepspeed falso (só inferência)

import os  # noqa: E402

# Protocolo num descritor privado; o fd 1 passa a apontar para o stderr. Assim, nem subprocessos
# (o download do modelo usa `git clone`) conseguem escrever lixo no canal do protocolo.
PROTO = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr


def reply(obj):
    PROTO.write(json.dumps(obj) + "\n")
    PROTO.flush()


def main():
    import os
    import pathlib

    if os.name == "nt":
        # O hparams.yaml do modelo foi salvo no Linux com tags PosixPath; no Windows vira WindowsPath.
        pathlib.PosixPath = pathlib.WindowsPath

    import soundfile as sf
    import torch
    import torchaudio
    from resemble_enhance.enhancer.inference import denoise, enhance

    device = "cuda" if torch.cuda.is_available() else "cpu"
    reply({"ok": True, "ready": True, "device": device})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                reply({"ok": True})
                return
            t0 = time.time()
            wav, sr = torchaudio.load(req["in"])
            wav = wav.mean(0)
            if req.get("mode", "enhance") == "denoise":
                out, osr = denoise(wav, sr, device)
            else:
                out, osr = enhance(wav, sr, device, nfe=int(req.get("nfe", 64)), solver="midpoint",
                                   lambd=float(req.get("lambd", 0.1)), tau=float(req.get("tau", 0.5)))
            sf.write(req["out"], out.cpu().numpy(), osr)
            reply({"ok": True, "out": req["out"], "sr": osr, "seconds": round(time.time() - t0, 2)})
        except Exception as exc:  # noqa: BLE001
            reply({"ok": False, "error": str(exc), "trace": traceback.format_exc()[-1500:]})


if __name__ == "__main__":
    main()
