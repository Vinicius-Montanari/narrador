"""Busca automática de voz: gera candidatos, mede e ranqueia contra o perfil-alvo.

Etapas:
  python ferramentas/busca_voz.py alvo      -> mede as referências e grava o perfil-alvo
  python ferramentas/busca_voz.py kokoro    -> vozes/misturas do Kokoro (timbre)
  python ferramentas/busca_voz.py refs      -> trata as melhores misturas (EQ/tom) e gera referências
  python ferramentas/busca_voz.py chatter   -> Chatterbox com cada referência e parâmetros

As referências de estilo (arquivos de outra voz) só são MEDIDAS; nunca são entregues ao clonador.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import torch  # noqa: F401
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import voz_metricas as VM  # noqa: E402

OUT = Path(__file__).parents[1] / "saida" / "_busca_voz"
OUT.mkdir(parents=True, exist_ok=True)
TARGET_FILE = OUT / "alvo.json"

REF_TEXT = ("Some doors in this town have been closed for a very long time. Tonight, I'll tell you what's "
            "waiting behind one of them. Get comfortable, listen closely... and try not to wonder who's "
            "listening back.")
STORY_TEXT = ("Clara found it wedged beneath the door of the guesthouse, the paper soft and yellowed, as if it "
              "had been waiting somewhere damp for a very long time. There was no stamp. No return address. "
              "Only two words, written in a careful, slanted hand.")


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def stage_target(paths):
    ms = [VM.analyze(p) for p in paths]
    keys = [k for k in VM.SCALE if all(m.get(k) is not None for m in ms)]
    target = {k: round(float(np.mean([m[k] for m in ms])), 4) for k in keys}
    target["mfcc"] = list(np.mean([m["mfcc"] for m in ms], axis=0).round(2))
    target["hf_ratio_db"] = float(np.mean([m["hf_ratio_db"] for m in ms]))
    # Objetivo: mais pausada que a referência.
    target["wps"] = round(target["wps"] * 0.88, 2)
    target["artic_wps"] = round(target["artic_wps"] * 0.93, 2)
    target["pause_mean"] = round(target["pause_mean"] * 1.3, 3)
    save("alvo.json", target)
    print(json.dumps({k: v for k, v in target.items() if k != "mfcc"}, indent=1))


def timbre_score(m, t):
    """Distância só de timbre (o que a referência do clonador transmite)."""
    parts = {
        "f0": abs(m["f0_hz"] - t["f0_hz"]) / 10,
        "centroid": abs(m["centroid_hz"] - t["centroid_hz"]) / 150,
        "hf": abs(m["hf_ratio_db"] - t["hf_ratio_db"]) / 1.5,
        "mfcc": float(np.sqrt(np.mean((np.array(m["mfcc"][1:13]) - np.array(t["mfcc"][1:13])) ** 2)) / 3),
    }
    return round(float(np.sqrt(np.mean(np.square(list(parts.values()))))), 3), {k: round(v, 2) for k, v in parts.items()}


def stage_kokoro():
    from kokoro import KModel, KPipeline

    t = load("alvo.json")
    model = KModel(repo_id="hexgrad/Kokoro-82M").to("cuda").eval()
    pipes = {l: KPipeline(lang_code=l, repo_id="hexgrad/Kokoro-82M", model=model) for l in "ab"}
    names = ["af_heart", "af_nicole", "af_bella", "af_sarah", "af_aoede", "af_kore", "af_river", "af_nova",
             "af_sky", "af_alloy", "af_jessica", "bf_emma", "bf_isabella", "bf_lily", "bf_alice"]
    packs = {n: pipes[n[0]].load_single_voice(n) for n in names}

    def render(label, pack, lang, speed=0.9):
        parts = [r.audio.cpu().numpy() for r in pipes[lang](REF_TEXT, voice=pack, speed=speed, split_pattern=None)]
        path = OUT / f"kokoro_{label}.wav"
        sf.write(path, np.concatenate(parts), 24000)
        m = VM.analyze(str(path))
        s, parts_ = timbre_score(m, t)
        return {"label": label, "file": str(path), "score": s, "parts": parts_,
                "f0": m["f0_hz"], "centroid": m["centroid_hz"], "hf": m["hf_ratio_db"]}

    results = [render(n, packs[n], n[0]) for n in names]
    results.sort(key=lambda r: r["score"])
    for r in results:
        print(f"{r['score']:6.3f}  {r['label']:24} f0={r['f0']} centr={r['centroid']} hf={r['hf']}")
    top = [r["label"] for r in results[:5]]
    blends = []
    for a, b in itertools.combinations(top, 2):
        for w in (0.35, 0.5, 0.65):
            pack = packs[a] * w + packs[b] * (1 - w)
            blends.append(render(f"{a}+{b}@{w}", pack, a[0]))
    results += blends
    results.sort(key=lambda r: r["score"])
    print("\n== melhores (inclui misturas) ==")
    for r in results[:12]:
        print(f"{r['score']:6.3f}  {r['label']:32} f0={r['f0']} centr={r['centroid']} hf={r['hf']}  {r['parts']}")
    save("kokoro.json", results)


REF_EXTRA = ("The house at the end of Hollow Lane had stood empty for years. Nobody remembered who had "
             "lived there last, and nobody wanted to ask.")


def stage_refs(n=4):
    """Gera referências de ~20 s com as melhores misturas do Kokoro (fala calma, sem música)."""
    from kokoro import KModel, KPipeline

    res = load("kokoro.json")
    model = KModel(repo_id="hexgrad/Kokoro-82M").to("cuda").eval()
    pipes = {l: KPipeline(lang_code=l, repo_id="hexgrad/Kokoro-82M", model=model) for l in "ab"}
    refs = []
    seen = set()
    for r in res:
        if len(refs) >= n:
            break
        label = r["label"]
        names = label.split("@")[0].split("+")
        if tuple(names) in seen and "@" in label:
            continue
        seen.add(tuple(names))
        if "@" in label:
            w = float(label.split("@")[1])
            pack = pipes["a"].load_single_voice(names[0]) * w + pipes["a"].load_single_voice(names[1]) * (1 - w)
        else:
            pack = pipes["a"].load_single_voice(names[0])
        lang = names[0][0]
        chunks = []
        for text in (REF_TEXT, REF_EXTRA):
            for sent in text.replace("... ", "…|").replace(". ", ".|").split("|"):
                audio = np.concatenate([x.audio.cpu().numpy() for x in
                                        pipes[lang](sent, voice=pack, speed=0.88, split_pattern=None)])
                chunks += [audio, np.zeros(int(0.45 * 24000), dtype=np.float32)]
        path = OUT / f"ref_{label.replace('+', '_').replace('@', '_')}.wav"
        sf.write(path, np.concatenate(chunks), 24000)
        refs.append({"label": label, "file": str(path)})
        print("ref", label, round(sum(len(c) for c in chunks) / 24000, 1), "s")
    save("refs.json", refs)


def judge(path: str, t: dict, expected: str) -> dict:
    import difflib
    import re

    m = VM.analyze(path)
    d, parts = VM.distance(m, t, timbre_weight=0.5)
    norm = lambda s: re.findall(r"[a-z']+", s.lower())  # noqa: E731
    acc = difflib.SequenceMatcher(None, norm(expected), norm(m.get("text", ""))).ratio()
    # Penaliza erro de leitura forte; chiado acima do alvo.
    penalty = max(0, 0.97 - acc) * 10 + max(0, m["hf_ratio_db"] - t["hf_ratio_db"] - 2) * 0.5
    return {"file": path, "style": d, "acc": round(acc, 3), "score": round(d + penalty, 3), "parts": parts,
            **{k: m.get(k) for k in ("wps", "artic_wps", "pause_mean", "f0_hz", "f0_std_st", "centroid_hz",
                                     "hf_ratio_db", "noise_floor_db")}}


def stage_chatter(grid=None, tag="chatter", text=STORY_TEXT, refs=None, reps=1):
    from narrador.engines.chatterbox_client import ChatterboxProcess

    t = load("alvo.json")
    refs = refs or load("refs.json")
    grid = grid or [{"exaggeration": e, "cfg_weight": c, "temperature": 0.8}
                    for e in (0.3, 0.45, 0.6) for c in (0.3, 0.5)]
    cb = ChatterboxProcess()
    results = []
    for ref in refs:
        for g in grid:
            for rep in range(reps):
                label = f"{ref['label']}|e{g['exaggeration']}|c{g['cfg_weight']}|t{g['temperature']}|r{rep}"
                out = OUT / f"{tag}_{abs(hash(label)) % 10**8}.wav"
                info = cb.synth_to_file(text, ref["file"], str(out), **g)
                r = {"label": label, "ref": ref["label"], **g, "gen_s": info["seconds"], **judge(str(out), t, text)}
                results.append(r)
                print(f"{r['score']:6.3f} style={r['style']:.3f} acc={r['acc']:.2f} wps={r['wps']} "
                      f"f0={r['f0_hz']} f0std={r['f0_std_st']} centr={r['centroid_hz']} hf={r['hf_ratio_db']} "
                      f"gen={r['gen_s']}s  {label}", flush=True)
    cb.stop()
    results.sort(key=lambda r: r["score"])
    save(f"{tag}.json", results)
    print("\n== melhores ==")
    for r in results[:8]:
        print(f"{r['score']:6.3f}  {r['label']}  {r['parts']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    stage = sys.argv[1]
    if stage == "alvo":
        stage_target(sys.argv[2:])
    elif stage == "kokoro":
        stage_kokoro()
    elif stage == "refs":
        stage_refs()
    elif stage == "chatter":
        stage_chatter()
