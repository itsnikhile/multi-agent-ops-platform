"""Structured traces, one JSON file per run, with a span per agent."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Span:
    name: str
    agent: str
    start_ms: float
    duration_ms: float
    attributes: dict = field(default_factory=dict)


@dataclass
class Trace:
    trace_id: str
    task: str
    spans: list[Span] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    @property
    def total_ms(self) -> float:
        # Parallel workers overlap, so this is wall time from the first
        # span start to the last span end, not a sum of durations.
        if not self.spans:
            return 0.0
        start = min(s.start_ms for s in self.spans)
        end = max(s.start_ms + s.duration_ms for s in self.spans)
        return round(end - start, 2)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["total_ms"] = self.total_ms
        data["agents"] = sorted({s.agent for s in self.spans})
        return data


class TraceRecorder:
    def __init__(self, trace_dir: Path | None = None):
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.trace: Trace | None = None
        self._lock = threading.Lock()

    def start(self, task: str) -> Trace:
        self.trace = Trace(trace_id=uuid.uuid4().hex[:16], task=task)
        return self.trace

    def span(self, name: str, agent: str, attributes: dict | None = None):
        recorder = self

        class _Span:
            def __enter__(self):
                self.t0 = time.perf_counter()
                return self

            def __exit__(self, *exc):
                duration = (time.perf_counter() - self.t0) * 1000
                if recorder.trace is not None:
                    with recorder._lock:
                        recorder.trace.spans.append(Span(
                            name=name, agent=agent,
                            start_ms=round(self.t0 * 1000, 2),
                            duration_ms=round(duration, 2),
                            attributes=attributes or {},
                        ))
                return False

        return _Span()

    def finish(self, input_tokens: int, output_tokens: int,
               cost_usd: float) -> Trace:
        assert self.trace is not None
        self.trace.input_tokens = input_tokens
        self.trace.output_tokens = output_tokens
        self.trace.estimated_cost_usd = round(cost_usd, 6)
        if self.trace_dir:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            path = self.trace_dir / f"{self.trace.trace_id}.json"
            path.write_text(json.dumps(self.trace.to_dict(), indent=2),
                            encoding="utf-8")
        return self.trace
