"""LiveKit STT adapter for NeMo-Speech.cpp's native realtime socket.

The generic OpenAI transcription adapter uploads an entire WAV before it can
decode it. This adapter keeps one websocket open, forwards 16 kHz PCM as it
arrives, and exposes NeMo's partial/final transcripts to LiveKit immediately.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp
from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    NotGivenOr,
    stt,
)
from livekit.agents.utils import AudioBuffer, is_given


def _realtime_url(base_url: str) -> str:
    parsed = urlsplit(base_url.rstrip("/"))
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.removesuffix("/v1") + "/v1/realtime"
    return urlunsplit((scheme, parsed.netloc, path, "", ""))


class NemoSpeechSTT(stt.STT):
    """English cache-aware streaming STT backed by NeMo-Speech.cpp."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "nemotron-speech-streaming-en-0.6b",
        api_key: str = "",
        endpointing_ms: int = 180,
        language: str = "en-US",
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                offline_recognize=True,
            )
        )
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key if api_key != "no-key-needed" else ""
        self._endpointing_ms = endpointing_ms
        self._language = language
        self._session: aiohttp.ClientSession | None = None

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "nvidia-nemo-speech.cpp"

    def _client(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
            self._session = aiohttp.ClientSession(headers=headers)
        return self._session

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        audio = rtc.combine_audio_frames(buffer)
        form = aiohttp.FormData()
        form.add_field(
            "file",
            audio.to_wav_bytes(),
            filename="speech.wav",
            content_type="audio/wav",
        )
        form.add_field("response_format", "json")
        form.add_field("language", language if is_given(language) else self._language)
        try:
            async with self._client().post(
                f"{self._base_url}/audio/transcriptions",
                data=form,
                timeout=aiohttp.ClientTimeout(total=conn_options.timeout),
            ) as response:
                payload = await response.json()
                if response.status >= 400:
                    raise APIConnectionError(str(payload))
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise APIConnectionError(str(exc)) from exc

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=uuid.uuid4().hex,
            alternatives=[
                stt.SpeechData(
                    text=str(payload.get("text", "")),
                    language=language if is_given(language) else self._language,
                )
            ],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.RecognizeStream:
        return _NemoSpeechStream(
            owner=self,
            language=language if is_given(language) else self._language,
            conn_options=conn_options,
        )

    async def aclose(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None


class _NemoSpeechStream(stt.RecognizeStream):
    def __init__(
        self,
        *,
        owner: NemoSpeechSTT,
        language: str,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(stt=owner, conn_options=conn_options, sample_rate=16000)
        self._owner = owner
        self._language = language

    async def _run(self) -> None:
        params = {"api_key": self._owner._api_key} if self._owner._api_key else None
        try:
            async with self._owner._client().ws_connect(
                _realtime_url(self._owner._base_url),
                params=params,
                heartbeat=20,
                timeout=self._conn_options.timeout,
            ) as socket:
                await socket.receive_json(timeout=self._conn_options.timeout)
                await socket.send_json(
                    {
                        "type": "session.update",
                        "session": {
                            "sample_rate": 16000,
                            "language": self._language,
                            "automatic_punctuation": True,
                            "endpointing_ms": self._owner._endpointing_ms,
                        },
                    }
                )

                sender = asyncio.create_task(self._send_audio(socket))
                receiver = asyncio.create_task(self._receive_events(socket))
                try:
                    done, _ = await asyncio.wait(
                        (sender, receiver), return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        task.result()
                finally:
                    for task in (sender, receiver):
                        task.cancel()
                    await asyncio.gather(sender, receiver, return_exceptions=True)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise APIConnectionError(str(exc)) from exc

    async def _send_audio(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):
                await socket.send_json({"type": "input_audio_buffer.commit"})
            else:
                await socket.send_bytes(bytes(item.data))

    async def _receive_events(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        partial = ""
        audio_seconds = 0.0
        request_id = uuid.uuid4().hex
        last_interim_at = 0.0
        async for message in socket:
            if message.type == aiohttp.WSMsgType.ERROR:
                raise APIConnectionError(str(socket.exception()))
            if message.type != aiohttp.WSMsgType.TEXT:
                continue
            event: dict[str, Any] = json.loads(message.data)
            event_type = event.get("type", "")
            audio_seconds = max(audio_seconds, float(event.get("audio_processed", 0.0)))

            if event_type.endswith("transcription.delta"):
                partial += str(event.get("delta", ""))
                now = time.monotonic()
                if partial.strip() and now - last_interim_at >= 0.08:
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(
                            type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                            request_id=request_id,
                            alternatives=[stt.SpeechData(text=partial, language=self._language)],
                        )
                    )
                    last_interim_at = now
            elif event_type.endswith("transcription.completed"):
                transcript = str(event.get("transcript", "")).strip()
                if transcript:
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(
                            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                            request_id=request_id,
                            alternatives=[stt.SpeechData(text=transcript, language=self._language)],
                        )
                    )
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.RECOGNITION_USAGE,
                        request_id=request_id,
                        recognition_usage=stt.RecognitionUsage(audio_duration=audio_seconds),
                    )
                )
                partial = ""
                audio_seconds = 0.0
                request_id = uuid.uuid4().hex
            elif event_type == "error":
                detail = event.get("error", {})
                raise APIConnectionError(str(detail.get("message", detail)))
