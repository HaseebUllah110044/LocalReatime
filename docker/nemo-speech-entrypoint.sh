#!/bin/sh
set -eu

model_path="${NEMO_ASR_MODEL_PATH:-/models/nemotron-speech-streaming-en-0.6b.q8_0.gguf}"
model_url="${NEMO_ASR_MODEL_URL:-https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b/resolve/main/nemotron-speech-streaming-en-0.6b.q8_0.gguf?download=true}"

if [ ! -s "$model_path" ]; then
    mkdir -p "$(dirname "$model_path")"
    temporary="${model_path}.download"
    trap 'rm -f "$temporary"' EXIT INT TERM
    echo "Downloading pinned Nemotron Q8 model to $model_path"
    curl --fail --location --retry 3 --continue-at - --output "$temporary" "$model_url"
    mv "$temporary" "$model_path"
    trap - EXIT INT TERM
fi

exec nemo-speech serve \
    --asr-model "$model_path" \
    --host 0.0.0.0 \
    --port "${STT_PORT:-8000}" \
    --gpu 0 \
    --threads 2 \
    --no-ui \
    --asr.streaming.rnnt_right_context "${NEMO_RNNT_RIGHT_CONTEXT:-1}" \
    --asr.batching.enabled false

