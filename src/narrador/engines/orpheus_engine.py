"""Orpheus TTS 3B (Canopy Labs) via transformers + decodificador SNAC.

O modelo é um Llama que gera "tokens de áudio" (7 por quadro de SNAC a 24 kHz).
No Windows não há vLLM, então usamos transformers direto em bfloat16 (~7 GB de VRAM).
"""

from __future__ import annotations

import gc

import numpy as np
import torch

from .. import config
from .base import Engine

VOICES = [
    ("tara", "feminina, conversacional e natural; a mais estável"),
    ("leah", "feminina, suave e calorosa"),
    ("jess", "feminina, mais enérgica"),
    ("mia", "feminina, jovem"),
    ("zoe", "feminina, clara"),
    ("leo", "masculina, grave"),
    ("dan", "masculina, casual"),
    ("zac", "masculina, jovem"),
]

START_HUMAN = 128259
END_TEXT = 128009
END_HUMAN = 128260
START_SPEECH = 128257
END_SPEECH = 128258
AUDIO_OFFSET = 128266


class OrpheusEngine(Engine):
    name = "orpheus"
    max_chars = 220
    supports_emotions = True

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.snac = None

    def load(self) -> None:
        if self.model is not None:
            return
        from snac import SNAC
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(config.ORPHEUS_REPO)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.ORPHEUS_REPO, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
        ).eval()
        self.snac = SNAC.from_pretrained(config.SNAC_REPO).to("cuda").eval()

    def unload(self) -> None:
        self.model = self.tokenizer = self.snac = None
        gc.collect()
        torch.cuda.empty_cache()

    def voices(self) -> list[dict]:
        return [{"id": v, "accent": "US", "description": d} for v, d in VOICES]

    def _decode(self, codes: list[int]) -> np.ndarray:
        n = len(codes) // 7
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        l1, l2, l3 = [], [], []
        for i in range(n):
            c = codes[7 * i : 7 * i + 7]
            l1.append(c[0])
            l2.append(c[1] - 4096)
            l3.append(c[2] - 2 * 4096)
            l3.append(c[3] - 3 * 4096)
            l2.append(c[4] - 4 * 4096)
            l3.append(c[5] - 5 * 4096)
            l3.append(c[6] - 6 * 4096)
        layers = [l1, l2, l3]
        if any(x < 0 or x >= 4096 for layer in layers for x in layer):
            raise ValueError("Orpheus gerou códigos de áudio inválidos")
        tensors = [torch.tensor(layer, device="cuda").unsqueeze(0) for layer in layers]
        with torch.inference_mode():
            audio = self.snac.decode(tensors)
        return audio.squeeze().float().cpu().numpy()

    def synthesize(self, text, voice, speed=1.0, temperature=0.6, seed=None, **extra):
        self.load()
        if seed is not None:
            torch.manual_seed(seed)
        prompt_ids = self.tokenizer(f"{voice}: {text}", return_tensors="pt").input_ids
        ids = torch.cat(
            [torch.tensor([[START_HUMAN]]), prompt_ids, torch.tensor([[END_TEXT, END_HUMAN]])], dim=1
        ).to("cuda")
        # ~15 caracteres/s de fala e ~86 tokens/s de áudio -> folga generosa.
        max_new = min(4000, int(len(text) * 9) + 400)
        with torch.inference_mode():
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                repetition_penalty=1.1,
                eos_token_id=END_SPEECH,
                pad_token_id=END_SPEECH,
            )
        gen = out[0, ids.shape[1] :].tolist()
        if START_SPEECH in gen:
            gen = gen[len(gen) - gen[::-1].index(START_SPEECH) :]
        codes = [t - AUDIO_OFFSET for t in gen if t >= AUDIO_OFFSET]
        audio = self._decode(codes[: len(codes) // 7 * 7])
        if speed and abs(speed - 1.0) > 0.01:
            audio = _time_stretch(audio, speed)
        return audio.astype(np.float32)


def _time_stretch(audio: np.ndarray, speed: float) -> np.ndarray:
    """Ajuste leve de velocidade sem mudar o tom (phase vocoder do torchaudio)."""
    import torchaudio.functional as F

    spec = torch.stft(torch.from_numpy(audio), n_fft=1024, hop_length=256,
                      window=torch.hann_window(1024), return_complex=True)
    phase_adv = torch.linspace(0, torch.pi * 256, spec.shape[0])[..., None]
    stretched = F.phase_vocoder(spec, speed, phase_adv)
    return torch.istft(stretched, n_fft=1024, hop_length=256, window=torch.hann_window(1024)).numpy()
