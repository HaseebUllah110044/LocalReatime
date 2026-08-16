"""Per-turn latency instrumentation and acceptance reporting."""

from __future__ import annotations

import json
import logging
import math
import time
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger("latency")


class LatencyTracker:
    """Record the only latency that matters to a voice user: silence to audio."""

    def __init__(self, *, path: str, target_ms: int, vad_min_silence_ms: int = 180) -> None:
        self.path = Path(path)
        self.target_ms = target_ms
        self.vad_min_silence_ms = vad_min_silence_ms
        self._turn: dict[str, Any] | None = None

    def attach(self, session: Any) -> None:
        session.on("user_state_changed", self._on_user_state)
        session.on("user_input_transcribed", self._on_transcript)
        session.on("agent_state_changed", self._on_agent_state)
        session.on("metrics_collected", self._on_metrics)

    def _on_user_state(self, event: Any) -> None:
        if event.new_state == "speaking":
            self._turn = {
                "turn_id": uuid.uuid4().hex[:12],
                "speech_started_at": event.created_at,
            }
        elif event.old_state == "speaking" and event.new_state == "listening":
            if self._turn is None:
                self._turn = {"turn_id": uuid.uuid4().hex[:12]}
            self._turn["speech_ended_at"] = event.created_at

    def _on_transcript(self, event: Any) -> None:
        if self._turn is None:
            return
        key = "final_transcript_at" if event.is_final else "first_interim_at"
        self._turn.setdefault(key, event.created_at)
        if event.is_final:
            self._turn["transcript"] = event.transcript

    def _on_agent_state(self, event: Any) -> None:
        if event.new_state != "speaking" or self._turn is None:
            return
        speech_end = self._turn.get("speech_ended_at")
        if speech_end is None or "first_audio_at" in self._turn:
            return
        self._turn["first_audio_at"] = event.created_at
        detected_latency_ms = max(0.0, (event.created_at - speech_end) * 1000)
        # UserStateChanged fires after Silero's silence guard. Include that
        # known guard in the acceptance number rather than hiding endpointing.
        latency_ms = detected_latency_ms + self.vad_min_silence_ms
        record = {
            "event": "turn_first_audio",
            "recorded_at": time.time(),
            **self._turn,
            "detected_end_to_first_audio_ms": round(detected_latency_ms, 1),
            "speech_end_to_first_audio_ms": round(latency_ms, 1),
            "vad_min_silence_ms": self.vad_min_silence_ms,
            "target_ms": self.target_ms,
            "target_met": latency_ms < self.target_ms,
        }
        self._write(record)
        verdict = "PASS" if record["target_met"] else "MISS"
        logger.info(
            "phase1 latency %s: %.1f ms (target <%d ms, turn=%s)",
            verdict,
            latency_ms,
            self.target_ms,
            record["turn_id"],
        )

    def _on_metrics(self, event: Any) -> None:
        metric = event.metrics
        payload = metric.model_dump(mode="json")
        self._write(
            {
                "event": "component_metric",
                "recorded_at": event.created_at,
                "turn_id": self._turn.get("turn_id") if self._turn else None,
                "metric": payload,
            }
        )

    def _write(self, record: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
        except OSError:
            logger.exception("could not write latency record to %s", self.path)


def latency_report(path: str, *, target_ms: int = 500) -> dict[str, Any]:
    values: list[float] = []
    report_path = Path(path)
    if not report_path.exists():
        return {"turns": 0, "target_ms": target_ms}
    for line in report_path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "turn_first_audio":
            values.append(float(row["speech_end_to_first_audio_ms"]))
    if not values:
        return {"turns": 0, "target_ms": target_ms}

    values.sort()

    def percentile(fraction: float) -> float:
        index = max(0, math.ceil(fraction * len(values)) - 1)
        return round(values[index], 1)

    met = sum(value < target_ms for value in values)
    return {
        "turns": len(values),
        "target_ms": target_ms,
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "min_ms": round(values[0], 1),
        "max_ms": round(values[-1], 1),
        "pass_rate": round(met / len(values), 3),
        "acceptance_met": percentile(0.95) < target_ms,
    }
