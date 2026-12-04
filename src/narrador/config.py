"""Caminhos e padrões do estúdio. Tudo pode ser trocado por variável de ambiente."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("NARRADOR_ROOT", Path(__file__).resolve().parents[2]))
STORIES_DIR = ROOT / "historias"
OUTPUT_DIR = ROOT / "saida"
MUSIC_DIR = ROOT / "musica"
LOG_DIR = ROOT / "logs"
VOICES_DIR = ROOT / "vozes"  # referências do Chatterbox (só vozes que você tem direito de usar)

HOST = os.environ.get("NARRADOR_HOST", "127.0.0.1")
PORT = int(os.environ.get("NARRADOR_PORT", "8765"))
BASE_URL = f"http://{HOST}:{PORT}"

SAMPLE_RATE = 24000

# Pesos do Orpheus (Canopy Labs, Apache 2.0). Usamos uma cópia local re-fatiada em pedaços de 400 MB:
# no Windows o carregamento mapeia cada arquivo inteiro na memória "commit", e o arquivo original de 5 GB
# estourava o arquivo de paginação (erro 1455). Sem a cópia local, cai no espelho do Hugging Face.
_LOCAL_ORPHEUS = ROOT / "modelos" / "orpheus-3b-0.1-ft"
ORPHEUS_REPO = os.environ.get(
    "NARRADOR_ORPHEUS_REPO",
    str(_LOCAL_ORPHEUS) if (_LOCAL_ORPHEUS / "config.json").exists() else "unsloth/orpheus-3b-0.1-ft",
)
SNAC_REPO = "hubertsiuzdak/snac_24khz"
WHISPER_MODEL = os.environ.get("NARRADOR_WHISPER", "small")

DEFAULTS = {
    # Voz padrão: Kokoro heart 65% + nicole 20% + aoede 15% ("F+aoede", íntima e mais macia),
    # escolhida de ouvido; a mais estável das misturas testadas.
    "engine": "kokoro",
    "voice": "af_heart:0.65,af_nicole:0.2,af_aoede:0.15",
    "speed": 0.92,
    "temperature": 0.8,
    "exaggeration": 0.45,
    "cfg_weight": 0.4,
    "sentence_gap": 0.38,
    "paragraph_gap": 0.95,
    "heading_gap": 1.6,
    "section_gap": 2.2,
    "target_lufs": -18.0,  # mais baixo e confortável para história calma (-16 soou alto demais)
    "music_db": -26.0,
    "verify": True,
    # Kokoro: gera o parágrafo inteiro e corta nas pausas (voz mais estável que frase a frase).
    "paragraph_mode": True,
    # Pós-processamento Resemble Enhance (44.1 kHz, menos aspereza). Parâmetros validados em ferramentas/.
    "hq": False,
    "hq_tau": 0.5,
    "hq_lambd": 0.1,
}

for d in (STORIES_DIR, OUTPUT_DIR, MUSIC_DIR, LOG_DIR, VOICES_DIR):
    d.mkdir(parents=True, exist_ok=True)
