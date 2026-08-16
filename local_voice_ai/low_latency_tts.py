"""Incremental English text chunking for low time-to-first-audio.

LiveKit's default sentence splitter waits for a complete sentence. For a local
voice assistant that can turn a fast LLM into hundreds of milliseconds of
avoidable silence. This tokenizer releases natural clauses early and applies a
hard length cap so Kokoro can start while the LLM is still generating.
"""

from __future__ import annotations

import uuid

from livekit.agents import tokenize


class LowLatencySentenceTokenizer(tokenize.SentenceTokenizer):
    def __init__(self, *, min_chars: int = 24, max_chars: int = 56) -> None:
        if min_chars < 8 or max_chars <= min_chars:
            raise ValueError("expected 8 <= min_chars < max_chars")
        self.min_chars = min_chars
        self.max_chars = max_chars

    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        del language
        chunks: list[str] = []
        remaining = text
        while remaining:
            boundary = self._boundary(remaining)
            if boundary is None:
                tail = remaining.strip()
                if tail:
                    chunks.append(tail)
                break
            chunks.append(remaining[:boundary].strip())
            remaining = remaining[boundary:].lstrip()
        return chunks

    def stream(self, *, language: str | None = None) -> tokenize.SentenceStream:
        del language
        return _LowLatencySentenceStream(self)

    def _boundary(self, text: str) -> int | None:
        for index, char in enumerate(text):
            length = index + 1
            at_word_end = length == len(text) or text[length].isspace()
            if at_word_end and char in ".!?" and length >= 8:
                return length
            if at_word_end and char in ",;:" and length >= self.min_chars:
                return length

        if len(text) < self.max_chars:
            return None
        cut = text.rfind(" ", self.min_chars, self.max_chars + 1)
        return cut + 1 if cut >= self.min_chars else None


class _LowLatencySentenceStream(tokenize.SentenceStream):
    def __init__(self, tokenizer: LowLatencySentenceTokenizer) -> None:
        super().__init__()
        self._tokenizer = tokenizer
        self._buffer = ""
        self._segment_id = uuid.uuid4().hex[:12]

    def push_text(self, text: str) -> None:
        self._check_not_closed()
        self._buffer += text
        self._drain()

    def _drain(self) -> None:
        while (boundary := self._tokenizer._boundary(self._buffer)) is not None:
            chunk = self._buffer[:boundary].strip()
            self._buffer = self._buffer[boundary:].lstrip()
            if chunk:
                self._event_ch.send_nowait(
                    tokenize.TokenData(token=chunk, segment_id=self._segment_id)
                )

    def flush(self) -> None:
        self._check_not_closed()
        chunk = self._buffer.strip()
        if chunk:
            self._event_ch.send_nowait(tokenize.TokenData(token=chunk, segment_id=self._segment_id))
        self._buffer = ""
        self._segment_id = uuid.uuid4().hex[:12]

    def end_input(self) -> None:
        self.flush()
        self._do_close()

    async def aclose(self) -> None:
        self._do_close()
