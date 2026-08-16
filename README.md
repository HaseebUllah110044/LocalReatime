<div align="center">
  <img src="./frontend/.github/assets/template-light.webp" alt="App Icon" width="80" />
  <h1>Local Voice Agent</h1>
  <p>This project's goal is to enable anyone to easily build a powerful, private, local voice AI agent.</p>
  <p>A real-time, fully local English voice assistant tuned for an RTX 3060 12 GB and Ryzen 7 7700. Powered by <a href="https://docs.livekit.io/agents?utm_source=local-voice-ai">LiveKit Agents</a>.</p>
  <p>To keep up with what I'm building or request new features <a href="https://x.com/intent/follow?screen_name=ShayneParlo">send me a DM on X</a></p>
</div>

## Overview

Phase one is an English-only low-latency path:

- **LiveKit server** (Go binary subprocess) for WebRTC signaling — skipped if `LIVEKIT_URL` points at LiveKit Cloud.
- **llama.cpp** (`llama-server` binary subprocess) for the LLM — default model is Gemma 4 E2B (quantization-aware-trained 4-bit, ~2.6 GB); swap it with `LLAMA_HF_REPO=org/repo:quant`. Skipped if `LLAMA_BASE_URL` points elsewhere.
- **NeMo-Speech.cpp + Nemotron Speech Streaming 0.6B Q8** — native cache-aware streaming STT on the GPU. Audio is decoded while the user speaks; there is no upload-then-transcribe wait.
- **Kokoro TTS** — CPU inference on the Ryzen. It receives short natural clauses and streams raw 24 kHz PCM without waiting to encode a complete response.
- **LiveKit Agents worker** — the orchestrator child.
- **FastAPI** in the supervisor itself, serving `POST /api/connection-details` (token minting) and the statically-exported Next.js frontend.

The GPU profile uses two containers: the application stack and the independently pinned native STT runtime. Both are local; no inference request leaves the machine. The app exposes `8080`, `7880`, `7881`, and `7882/udp`.

## Getting started

The CPU command is a portability fallback using faster-whisper, not the phase-one latency profile:

```bash
docker compose up --build
```

Open <http://localhost:8080>. The terminal logs readiness and the frontend shows
per-service startup state. Weights are cached in the `models` volume.

### GPU (NVIDIA)

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

The overlay builds the pinned native NeMo-Speech.cpp service for RTX 3060
(`sm_86`), offloads Gemma fully (`LLAMA_N_GPU_LAYERS=999`), and keeps Kokoro on
eight CPU threads to prevent GPU contention. Requires the [NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) —
verify with `docker run --gpus all ubuntu nvidia-smi`.

The first run downloads the LLM and the roughly 700 MB Nemotron Q8 GGUF into the
`models` volume. Later runs use the cached local files.

### Phase-one latency acceptance

The target is measured from the estimated acoustic end of user speech to the
first agent audio playout state. The report explicitly includes the configured
180 ms VAD silence guard instead of hiding endpointing time. Every turn is appended to
`/models/metrics/latency.jsonl` and logged as `PASS` or `MISS` against 500 ms.
Component records in the same JSONL file expose STT, LLM, TTS, and end-of-utterance
timings, so a missed target can be attributed instead of guessed at.

Watch raw measurements while testing the Docker GPU profile:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec app \
  tail -f /models/metrics/latency.jsonl
```

After at least 30 normal spoken turns on the target machine, summarize them:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec app \
  python -m local_voice_ai latency-report
```

Phase one passes when measured p95 is below 500 ms. The implementation removes
the known buffering barriers, but this is a hardware acceptance target—not a
latency claim made without running the workload on the Ryzen 7 7700 / RTX 3060.

### Apple Silicon

Docker on macOS is a VM with no Metal access. For GPU (Metal) inference, run bare-metal via
[Local development](#local-development-no-docker) below, where `llama-server`
picks up Metal automatically.

## Swapping in cloud providers

Each service has a single "manage" decision driven by its base URL — point it at a remote endpoint and the local subprocess is skipped:

| Goal                              | Set                                                                                  |
| --------------------------------- | ------------------------------------------------------------------------------------ |
| Use LiveKit Cloud                 | `LIVEKIT_URL=wss://your-project.livekit.cloud` (+ `LIVEKIT_API_KEY` / `…_SECRET`)   |
| Use OpenAI for the LLM            | `LLAMA_BASE_URL=https://api.openai.com/v1`, `LLAMA_MODEL=gpt-4o-mini`, `LLAMA_API_KEY=sk-…` |
| Use a remote OpenAI-compatible STT| `STT_BASE_URL=…`, `STT_MODEL=…`, `STT_API_KEY=…`                                     |
| Use a remote OpenAI-compatible TTS| `TTS_BASE_URL=…`, `TTS_API_KEY=…`                                                    |

The supervisor logs which children it manages on startup.

## Local development (no Docker)

Requires Python 3.11+, plus the `livekit-server` and `llama-server` binaries on
your PATH (macOS: `brew install livekit llama.cpp`).

```bash
# Python side
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m local_voice_ai serve

# Frontend side, in another shell (only needed if you're editing the UI)
cd frontend && pnpm install && pnpm run dev
```

`requirements.txt` is generated from `uv.lock` and pins the complete runtime,
including Kokoro and the faster-whisper fallback. Its CPU-only PyTorch wheel is
intentional: Kokoro uses the Ryzen while the RTX 3060 is reserved for llama.cpp
and native streaming STT. Use Python 3.11 for the same runtime version used by
the container.

For a bare-metal run, raw latency events are written to
`data/metrics/latency.jsonl` by default:

```bash
tail -f data/metrics/latency.jsonl
python -m local_voice_ai latency-report
# Or inspect a different capture:
python -m local_voice_ai latency-report --path /path/to/latency.jsonl
```

## Architecture

```
┌──────────────────────── single container ────────────────────────┐
│  python -m local_voice_ai serve                                  │
│  │                                                                │
│  ├── child: livekit-server     (skipped if LIVEKIT_URL external) │
│  ├── child: llama-server       (skipped if LLAMA_BASE_URL ext.)  │
│  ├── child: whisper (portable CPU fallback only)                 │
│  ├── child: kokoro             (skipped if TTS_BASE_URL ext.)    │
│  ├── child: livekit-agents worker                                │
│  └── in-process: FastAPI on :8080                                 │
│        ├── POST /api/connection-details  (token minting)         │
│        ├── GET  /api/status              (per-child readiness)   │
│        └── GET  /*                       (static frontend)       │
└───────────────────────────────────────────────────────────────────┘
```

## Project structure

```
.
├─ local_voice_ai/         # Python package: supervisor + agent + services
│  ├─ __main__.py          # python -m local_voice_ai serve
│  ├─ supervisor.py        # async process supervisor
│  ├─ config.py            # env-driven config + manage-X flags
│  ├─ api.py               # FastAPI: token route, status, static frontend
│  ├─ agent.py             # LiveKit Agents worker
│  ├─ wakeword.py          # optional "hey livekit" gate for the agent
│  └─ services/
│     ├─ whisper/server.py
│     └─ kokoro/server.py
├─ Dockerfile.stt         # pinned CUDA NeMo-Speech.cpp build for RTX 3060
├─ frontend/               # Next.js (configured for static export)
├─ tests/                  # pytest suite
├─ Dockerfile              # multi-stage build
├─ docker-compose.yml      # one service (CPU default)
├─ docker-compose.gpu.yml  # NVIDIA overlay: CUDA build + GPU reservation
├─ .github/workflows/      # CI: tests + multi-arch image publish to GHCR
└─ pyproject.toml          # one Python package, one venv
```

## Environment variables

See `.env` for the full list. The most important ones:

- `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` — local-default; override for cloud.
- `LLAMA_BASE_URL`, `LLAMA_MODEL`, `LLAMA_HF_REPO`, `LLAMA_N_GPU_LAYERS`
- `LLAMA_OFFLINE` — offline LLM startup. Auto by default: once the model is cached, it starts with no internet (skips the Hugging Face lookup); the first run still downloads. Set `LLAMA_OFFLINE=1` to force it, or `0` to always re-check. `LLAMA_MODEL_PATH=/models/…​.gguf` loads a local file directly instead.
- `WAKE_WORD=1` — the agent joins deaf and only starts listening after it hears **“Hey LiveKit”** (on-device detection via [livekit-wakeword](https://github.com/livekit/livekit-wakeword), model baked into the image). `WAKE_WORD_THRESHOLD` (default `0.5`) tunes sensitivity; scores are logged at DEBUG for calibration.
- `STT_PROVIDER` (`nemo_cpp`|`whisper`), `STT_BASE_URL`, `STT_MODEL`, `STT_ENDPOINTING_MS`. The GPU overlay configures `nemo_cpp` automatically.
- `TTS_BASE_URL`, `TTS_VOICE`
- `LATENCY_TARGET_MS`, `LATENCY_LOG_PATH`, `VAD_MIN_SILENCE_MS`, `TTS_MIN_CHUNK_CHARS`, `TTS_MAX_CHUNK_CHARS`
- `WEB_PORT` (default `8080`)
- `MANAGE_LIVEKIT`, `MANAGE_LLAMA`, `MANAGE_STT`, `MANAGE_TTS` — explicit overrides for the auto-detected "is the URL external?" logic.

## Credits

- LiveKit: <https://livekit.io/>
- LiveKit Agents: <https://docs.livekit.io/agents/>
- NVIDIA NeMo-Speech.cpp: <https://github.com/NVIDIA/NeMo-Speech.cpp>
- NVIDIA Nemotron Speech: <https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b>
- llama.cpp: <https://github.com/ggml-org/llama.cpp>
- Gemma 4 (default LLM, Unsloth QAT GGUF): <https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF>
- Kokoro TTS: <https://github.com/hexgrad/kokoro>
- faster-whisper (Whisper fallback): <https://github.com/SYSTRAN/faster-whisper>
- livekit-wakeword ("hey livekit" detection): <https://github.com/livekit/livekit-wakeword>
