"""Pós-produção: corte de silêncio, emenda com pausas, loudness, trilha de fundo e exportação."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def trim_silence(audio: np.ndarray, sr: int, threshold_db: float = -50.0, pad: float = 0.09) -> np.ndarray:
    # Limiar baixo e folga generosa: consoantes suaves ("F", "S", "H") no início/fim não podem ser cortadas.
    if audio.size == 0:
        return audio
    win = int(sr * 0.01)
    frames = len(audio) // win
    if frames == 0:
        return audio
    rms = np.sqrt(np.mean(audio[: frames * win].reshape(frames, win) ** 2, axis=1) + 1e-12)
    loud = np.where(20 * np.log10(rms) > threshold_db)[0]
    if loud.size == 0:
        return audio[:0]
    start = max(0, loud[0] * win - int(pad * sr))
    end = min(len(audio), (loud[-1] + 1) * win + int(pad * sr))
    return audio[start:end]


def fade(audio: np.ndarray, sr: int, ms: float = 8.0) -> np.ndarray:
    n = min(int(sr * ms / 1000), len(audio) // 2)
    if n > 0:
        audio = audio.copy()
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        audio[:n] *= ramp
        audio[-n:] *= ramp[::-1]
    return audio


def silence(seconds: float, sr: int) -> np.ndarray:
    return np.zeros(int(max(0.0, seconds) * sr), dtype=np.float32)


def loudness_normalize(audio: np.ndarray, sr: int, target_lufs: float, peak_db: float = -1.5) -> np.ndarray:
    import pyloudnorm as pyln

    if audio.size < sr:
        return audio
    meter = pyln.Meter(sr)
    current = meter.integrated_loudness(audio)
    if np.isfinite(current):
        audio = audio * (10 ** ((target_lufs - current) / 20))
    peak = np.max(np.abs(audio)) + 1e-9
    limit = 10 ** (peak_db / 20)
    if peak > limit:
        # Limitador suave só nos picos (tanh), mantém o resto intacto.
        over = np.abs(audio) > limit * 0.8
        audio = np.where(over, np.sign(audio) * limit * np.tanh(np.abs(audio) / limit), audio)
    return audio.astype(np.float32)


def master(audio: np.ndarray, sr: int, target_lufs: float, peak_db: float = -2.0) -> np.ndarray:
    """Masterização de voz: tira graves inúteis, compressão suave, volume alvo e limitador de verdade.

    O Kokoro sai com ~19 dB de diferença entre pico e média. Só aumentar o ganho até o volume alvo jogava
    os picos acima do teto digital, e a saturação (tanh) distorcia as sílabas fortes ~50x por minuto.
    Aqui o compressor reduz essa diferença de forma suave antes do ganho, e o limitador só pega o resto.
    """
    import pyloudnorm as pyln
    from pedalboard import Compressor, HighpassFilter, Pedalboard

    if audio.size < sr:
        return audio
    x = audio.astype(np.float32)[None, :]
    pre = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=70),
        Compressor(threshold_db=-26, ratio=2.5, attack_ms=12, release_ms=160),
    ])
    x = pre(x, sr)[0].astype(np.float64)
    current = pyln.Meter(sr).integrated_loudness(x)
    if np.isfinite(current):
        x = x * (10 ** ((target_lufs - current) / 20))
    # Obs.: o Limiter do pedalboard (JUCE) aplica ganho automático até 0 dBFS — não serve aqui.
    return lookahead_limiter(x, sr, peak_db).astype(np.float32)


def lookahead_limiter(x: np.ndarray, sr: int, ceiling_db: float = -2.0, lookahead_ms: float = 5.0,
                      release_ms: float = 80.0) -> np.ndarray:
    """Limitador com antecipação: reduz o ganho suavemente ANTES do pico chegar, sem saturar a forma de onda."""
    from scipy.ndimage import minimum_filter1d
    from scipy.signal import filtfilt

    ceiling = 10 ** (ceiling_db / 20)
    need = np.minimum(1.0, ceiling / (np.abs(x) + 1e-12))  # ganho necessário em cada amostra
    look = max(1, int(sr * lookahead_ms / 1000))
    g = minimum_filter1d(need, size=2 * look + 1, mode="nearest")  # começa a baixar 'look' amostras antes
    a = np.exp(-1.0 / (sr * release_ms / 1000))
    g_smooth = filtfilt([1 - a], [1, -a], g)  # suaviza nos dois sentidos (sem "bombear")
    g = np.minimum(g, g_smooth)  # a suavização nunca pode deixar passar acima do teto
    y = x * g
    return np.clip(y, -ceiling, ceiling)  # segurança; na prática não deve atuar


def _resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    from scipy.signal import resample_poly
    from math import gcd

    g = gcd(sr_in, sr_out)
    return resample_poly(audio, sr_out // g, sr_in // g).astype(np.float32)


def mix_music(voice: np.ndarray, sr: int, music_path: Path, music_db: float,
              lead_in: float = 3.0, tail: float = 4.0) -> np.ndarray:
    """Coloca a trilha em loop por baixo da voz, com entrada e saída suaves."""
    music, msr = sf.read(str(music_path), dtype="float32", always_2d=True)
    music = _resample(music.mean(axis=1), msr, sr)
    total = len(voice) + int((lead_in + tail) * sr)
    reps = int(np.ceil(total / max(1, len(music))))
    bed = np.tile(music, reps)[:total]
    rms = np.sqrt(np.mean(bed**2) + 1e-12)
    bed = bed / rms * (10 ** (music_db / 20))  # music_db = nível RMS da trilha em dBFS
    fade_n = int(3.0 * sr)
    env = np.ones(total, dtype=np.float32)
    env[:fade_n] = np.linspace(0, 1, fade_n)
    env[-fade_n:] = np.linspace(1, 0, fade_n)
    out = bed * env
    start = int(lead_in * sr)
    out[start : start + len(voice)] += voice
    return out.astype(np.float32)


def export(audio: np.ndarray, sr: int, base: Path, mp3_kbps: int = 192) -> dict:
    import lameenc

    base.parent.mkdir(parents=True, exist_ok=True)
    wav = base.with_suffix(".wav")
    mp3 = base.with_suffix(".mp3")
    sf.write(str(wav), audio, sr, subtype="PCM_16")
    enc = lameenc.Encoder()
    enc.set_bit_rate(mp3_kbps)
    enc.set_in_sample_rate(sr)
    enc.set_channels(1)
    enc.set_quality(2)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
    mp3.write_bytes(enc.encode(pcm) + enc.flush())
    return {"wav": str(wav), "mp3": str(mp3)}


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_srt(segments: list[dict], path: Path) -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        lines += [str(i), f"{srt_time(seg['start'])} --> {srt_time(seg['end'])}", seg["text"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)
