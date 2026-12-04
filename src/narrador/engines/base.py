from __future__ import annotations

import numpy as np


class Engine:
    name = "base"
    sample_rate = 24000
    max_chars = 240
    supports_emotions = False

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def voices(self) -> list[dict]:
        return []

    def synthesize(self, text: str, voice: str, speed: float = 1.0, temperature: float = 0.6,
                   seed: int | None = None, **extra) -> np.ndarray:
        raise NotImplementedError
