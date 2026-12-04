"""Processo persistente do Chatterbox. Fala JSON por linha no stdin/stdout.

Pedido:   {"text": "...", "ref": "voz.wav", "out": "saida.wav", "exaggeration": 0.5,
           "cfg_weight": 0.5, "temperature": 0.8, "seed": 123}
Resposta: {"ok": true, "out": "saida.wav", "sr": 24000, "seconds": 1.9}
Também aceita {"cmd": "ping"} e {"cmd": "quit"}.
"""

import contextlib
import json
import random
import sys
import time
import traceback

import os  # noqa: E402

# Protocolo num descritor privado; fd 1 → stderr (prints de bibliotecas e subprocessos não corrompem nada).
PROTO = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr


def reply(obj):
    PROTO.write(json.dumps(obj) + "\n")
    PROTO.flush()


def main():
    import soundfile as sf
    import torch
    from chatterbox.tts import ChatterboxTTS

    model = ChatterboxTTS.from_pretrained(device="cuda")
    current_ref = None
    reply({"ok": True, "ready": True, "sr": model.sr})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                reply({"ok": True})
                return
            if req.get("cmd") == "ping":
                reply({"ok": True})
                continue
            t0 = time.time()
            seed = req.get("seed")
            if seed is None:
                seed = random.randrange(2**31)
            torch.manual_seed(seed)
            exag = float(req.get("exaggeration", 0.5))
            if req["ref"] != current_ref:
                model.prepare_conditionals(req["ref"], exaggeration=exag)
                current_ref = req["ref"]
            with torch.inference_mode():
                wav = model.generate(
                    req["text"],
                    exaggeration=exag,
                    cfg_weight=float(req.get("cfg_weight", 0.5)),
                    temperature=float(req.get("temperature", 0.8)),
                    repetition_penalty=float(req.get("repetition_penalty", 1.2)),
                    min_p=float(req.get("min_p", 0.05)),
                )
            sf.write(req["out"], wav.squeeze(0).cpu().numpy(), model.sr)
            reply({"ok": True, "out": req["out"], "sr": model.sr, "seed": seed,
                   "seconds": round(time.time() - t0, 2)})
        except Exception as exc:  # noqa: BLE001
            reply({"ok": False, "error": f"{exc}", "trace": traceback.format_exc()[-1200:]})


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        main()
