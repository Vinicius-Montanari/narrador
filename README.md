# narrador

Estúdio de narração local. Você escreve o roteiro em Markdown e ele devolve a história narrada em
MP3 e WAV, com legenda `.srt`. Tudo roda na sua GPU, sem serviço pago, e cada trecho é conferido
com o Whisper para refazer o que saiu errado.

Funciona pela interface web, pela API HTTP ou como servidor MCP, para o Claude escrever e
narrar no mesmo fluxo.

> *A local narration studio: Markdown script in, mastered MP3/WAV and subtitles out. TTS with
> Kokoro or Chatterbox on your own GPU, every chunk checked with Whisper, plus a web UI and an MCP
> server.*

## O que ele faz

- **Três motores de voz.** O Kokoro é o padrão: rápido, estável e aceita mistura de vozes, como
  `af_heart:0.65,af_nicole:0.2,af_aoede:0.15`. O Chatterbox copia o timbre de um áudio de
  referência em `vozes/`. O Orpheus está disponível, mas é lento e instável numa GPU de 10 GB.
- **Parágrafo inteiro de uma vez.** No modo padrão, o Kokoro gera o parágrafo todo e o estúdio
  corta nas pausas entre frases. Com mais contexto a voz oscila menos, e a geração fica cerca de
  4 vezes mais rápida.
- **Conferência com o Whisper.** Com `verify=True`, cada trecho é transcrito e comparado com o
  roteiro. Os suspeitos voltam em `flagged` e podem ser refeitos com `regenerate`.
- **Masterização.** Passa-alta em 70 Hz, compressor suave, -18 LUFS e limitador com pico em
  -2 dBFS. Uma trilha de fundo opcional entra a -26 dB.
- **Ferramentas de medição** em `ferramentas/`: jitter, shimmer, HNR, quebras de voz e
  instabilidade frase a frase, para comparar vozes com números, além do ouvido.

## Formato do roteiro

Os roteiros ficam em `historias/<nome>.md`. Veja [`historias/exemplo.md`](historias/exemplo.md).

```text
---
title: The Lighthouse Log      (opcional, assim como voice, engine e speed)
---
Linha em branco                pausa de parágrafo
# Título                       lido com uma pausa maior
[pause 2.5]                    pausa explícita, em segundos
***                            quebra de cena
% nota                         não é lida
```

## Instalar

Precisa do [uv](https://docs.astral.sh/uv/) e de uma GPU NVIDIA com CUDA 12.6. Foi testado no
Windows.

```bash
git clone https://github.com/Vinicius-Montanari/narrador.git
cd narrador
uv sync
```

O Chatterbox e o Resemble Enhance rodam em ambientes separados, para as dependências não
brigarem. Instale só os que for usar:

```bash
cd motores/chatterbox && uv sync
cd motores/enhance && uv sync
```

## Usar

Suba o servidor e abra <http://127.0.0.1:8765>. No Windows, `iniciar.bat` faz os dois.

```bash
uv run narrador-server
```

Para usar pelo Claude Code, registre o MCP. Ele sobe o servidor sozinho se for preciso.

```bash
claude mcp add narrador -- uv --directory /caminho/para/narrador run narrador-mcp
```

Ferramentas do MCP: `status`, `list_voices`, `list_stories`, `list_music`, `preview`, `narrate`,
`job_status`, `wait_for_job`, `regenerate`, `cancel_job` e `unload_models`.

A saída fica em `saida/<nome>/`: `.mp3`, `.wav`, `.srt` e um `.json` com os trechos e as notas do
Whisper. As pastas podem ser trocadas com `NARRADOR_ROOT`, e a porta com `NARRADOR_PORT`.

## Vozes de referência

Use no Chatterbox apenas vozes que você tem direito de usar: a sua, a de quem autorizou, ou uma
voz sintética feita no próprio Kokoro. Não use a voz de uma pessoa real sem autorização, nem
áudio gerado por serviços de TTS de terceiros.

## Licença

O código é [MIT](LICENSE). Cada modelo tem a licença dele: Kokoro e Orpheus usam Apache 2.0, e o
Chatterbox usa MIT. Confira os termos antes de usar.
