"""Low-latency English LiveKit Agents worker."""

import asyncio
import logging
import os
from collections.abc import AsyncGenerator, AsyncIterable

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    ModelSettings,
    cli,
    tts,
    utils,
)
from livekit.plugins import openai, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

from .latency import LatencyTracker
from .low_latency_tts import LowLatencySentenceTokenizer
from .providers.nemo_speech import NemoSpeechSTT

logger = logging.getLogger("agent")

load_dotenv(".env.local")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a fast, friendly English voice assistant. Answer immediately and "
                "front-load the useful information. Use one or two short conversational "
                "sentences unless the user explicitly asks for detail. Do not use markdown, "
                "lists, emojis, filler, or describe your reasoning."
            ),
        )

    async def tts_node(
        self,
        text: AsyncIterable[str],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[rtc.AudioFrame, None]:
        """Start Kokoro on the first complete clause instead of the full sentence."""
        del model_settings
        activity = self._get_activity_or_raise()
        if activity.tts is None:
            raise RuntimeError("TTS is not configured")
        min_chars = int(os.getenv("TTS_MIN_CHUNK_CHARS", "24"))
        max_chars = int(os.getenv("TTS_MAX_CHUNK_CHARS", "56"))
        wrapped = tts.StreamAdapter(
            tts=activity.tts,
            sentence_tokenizer=LowLatencySentenceTokenizer(
                min_chars=min_chars,
                max_chars=max_chars,
            ),
        )
        conn_options = activity.session.conn_options.tts_conn_options
        async with wrapped.stream(conn_options=conn_options) as stream:

            async def forward_input() -> None:
                async for chunk in text:
                    stream.push_text(chunk)
                stream.end_input()

            forward_task = asyncio.create_task(forward_input())
            try:
                async for event in stream:
                    yield event.frame
            finally:
                await utils.aio.cancel_and_wait(forward_task)


server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    # Silero's 550 ms default alone exceeds our perceived-latency budget.
    # 180 ms remains tolerant of short English pauses while allowing a turn to
    # commit early enough for sub-500 ms speech-end-to-audio on target hardware.
    proc.userdata["vad"] = silero.VAD.load(
        min_silence_duration=int(os.getenv("VAD_MIN_SILENCE_MS", "180")) / 1000,
        prefix_padding_duration=0.25,
    )


server.setup_fnc = prewarm


@server.rtc_session()
async def my_agent(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}

    llama_model = os.getenv("LLAMA_MODEL", "gemma-4-e2b")
    llama_base_url = os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    llama_api_key = os.getenv("LLAMA_API_KEY", "no-key-needed")

    stt_provider = os.getenv("STT_PROVIDER", "whisper").lower()
    if stt_provider == "whisper":
        default_stt_base_url = "http://127.0.0.1:8000/v1"
        default_stt_model = "Systran/faster-whisper-small"
    else:
        default_stt_base_url = "http://127.0.0.1:8000/v1"
        default_stt_model = "nemotron-speech-streaming-en-0.6b"

    stt_base_url = os.getenv("STT_BASE_URL", default_stt_base_url)
    stt_model = os.getenv("STT_MODEL", default_stt_model)
    stt_api_key = os.getenv("STT_API_KEY", "no-key-needed")

    tts_base_url = os.getenv("TTS_BASE_URL", "http://127.0.0.1:8880/v1")
    tts_voice = os.getenv("TTS_VOICE", "af_nova")
    tts_api_key = os.getenv("TTS_API_KEY", "no-key-needed")

    logger.info(
        "agent session: stt=%s/%s llm=%s/%s tts=%s",
        stt_provider,
        stt_model,
        llama_base_url,
        llama_model,
        tts_base_url,
    )

    wake_word = os.getenv("WAKE_WORD", "").strip().lower() in {"1", "true", "yes", "on"}
    wake_word_model = os.getenv("WAKE_WORD_MODEL", "/app/models/wakeword/hey_livekit.onnx")
    wake_word_threshold = float(os.getenv("WAKE_WORD_THRESHOLD", "0.5"))

    speech_to_text = (
        NemoSpeechSTT(
            base_url=stt_base_url,
            model=stt_model,
            api_key=stt_api_key,
            endpointing_ms=int(os.getenv("STT_ENDPOINTING_MS", "180")),
        )
        if stt_provider == "nemo_cpp"
        else openai.STT(base_url=stt_base_url, model=stt_model, api_key=stt_api_key)
    )

    session = AgentSession(
        stt=speech_to_text,
        llm=openai.LLM(
            base_url=llama_base_url,
            model=llama_model,
            api_key=llama_api_key,
            temperature=0.3,
            max_completion_tokens=96,
            extra_body={"cache_prompt": True},
        ),
        # The model name selects the wire protocol the openai TTS plugin uses:
        # only {"tts-1", "tts-1-hd"} use the raw-audio-bytes stream that the
        # Kokoro server speaks. Any other name (e.g. "kokoro") routes the plugin
        # into the gpt-4o-mini-tts SSE reader, which parses Kokoro's binary audio
        # body as text, pushes zero frames, and raises "no audio frames were
        # pushed". Kokoro ignores the model field, so "tts-1" is purely a
        # protocol selector here.
        tts=openai.TTS(
            base_url=tts_base_url,
            model="tts-1",
            voice=tts_voice,
            api_key=tts_api_key,
            response_format="pcm",
        ),
        vad=ctx.proc.userdata["vad"],
        turn_handling={
            "turn_detection": MultilingualModel(),
            "endpointing": {"mode": "fixed", "min_delay": 0.12, "max_delay": 0.8},
            "interruption": {
                "enabled": True,
                "mode": "vad",
                "min_duration": 0.18,
                "resume_false_interruption": True,
            },
            "preemptive_generation": {
                "enabled": True,
                "preemptive_tts": True,
                "max_speech_duration": 10.0,
                "max_retries": 3,
            },
        },
    )

    LatencyTracker(
        path=os.getenv("LATENCY_LOG_PATH", "data/metrics/latency.jsonl"),
        target_ms=int(os.getenv("LATENCY_TARGET_MS", "500")),
        vad_min_silence_ms=int(os.getenv("VAD_MIN_SILENCE_MS", "180")),
    ).attach(session)

    await session.start(agent=Assistant(), room=ctx.room)
    await ctx.connect()

    if wake_word:
        # Join deaf, wait for the wake phrase, then wake up and greet.
        from .wakeword import wait_for_wake_word

        session.input.set_audio_enabled(False)
        participant = await ctx.wait_for_participant()
        try:
            await wait_for_wake_word(participant, wake_word_model, wake_word_threshold)
        except Exception:
            # Fail open: a broken detector shouldn't brick the assistant.
            logger.exception("wake word detection failed; enabling audio input")
        session.input.set_audio_enabled(True)
        session.generate_reply(
            instructions=(
                "You just woke up because the user said the wake phrase. "
                "Greet them very briefly and ask how you can help."
            )
        )
    else:
        # Speak first so the user knows the audio path works.
        session.generate_reply(
            instructions=(
                "Greet the user warmly in one short sentence and invite them to ask you anything."
            )
        )


if __name__ == "__main__":
    cli.run_app(server)
