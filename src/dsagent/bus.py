"""Structured inter-agent MessageBus and deterministic TraceRecorder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dsagent.determinism import LogicalClock, canonical_json, sha256_text, utc_now_iso
from dsagent.schemas import Message, MsgType, SkillRef


class TraceRecorder:
    """Records all inter-agent messages and computes wall-time-independent trace digest."""

    def __init__(self, trace_path: Path, digest_path: Path) -> None:
        self.trace_path = trace_path
        self.digest_path = digest_path
        self.messages: list[Message] = []
        self.run_manifest: dict[str, Any] = {}

    def record(self, msg: Message) -> None:
        self.messages.append(msg)

    def _strip_nondeterministic(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: self._strip_nondeterministic(v)
                for k, v in obj.items()
                if k not in {"wall_time", "duration_sec", "elapsed_sec", "timestamp"}
            }
        if isinstance(obj, list):
            return [self._strip_nondeterministic(v) for v in obj]
        return obj

    def compute_digest(self) -> str:
        stripped = [
            self._strip_nondeterministic(m.model_dump(mode="json"))
            for m in self.messages
        ]
        return sha256_text(canonical_json(stripped))

    def flush(self) -> str:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        digest = self.compute_digest()
        payload = {
            "run_manifest": self.run_manifest,
            "trace_digest": digest,
            "message_count": len(self.messages),
            "messages": [m.model_dump(mode="json") for m in self.messages],
        }
        self.trace_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.digest_path.write_text(digest + "\n", encoding="utf-8")
        return digest


class MessageBus:
    """Typed message router between agents backed by LogicalClock and TraceRecorder."""

    def __init__(self, clock: LogicalClock, recorder: TraceRecorder) -> None:
        self.clock = clock
        self.recorder = recorder

    def emit(
        self,
        *,
        sender: str,
        recipient: str,
        msg_type: MsgType,
        stage: str,
        payload: dict[str, Any],
        skill_refs: list[SkillRef] | None = None,
        parent_id: str | None = None,
    ) -> Message:
        step = self.clock.tick()
        msg = Message(
            id=f"msg-{step:05d}",
            step=step,
            wall_time=utc_now_iso(),
            sender=sender,
            recipient=recipient,
            type=msg_type,
            stage=stage,
            payload=payload,
            skill_refs=skill_refs or [],
            parent_id=parent_id,
        )
        self.recorder.record(msg)
        return msg
