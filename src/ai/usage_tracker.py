"""Thread-safe accumulator for OpenAI token usage across the parallel AI phase."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock


@dataclass
class UsageTracker:
    records: list[dict] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock)

    def record(self, *, page_order: int, call_type: str, model: str, usage) -> None:
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        total_tokens = getattr(usage, "total_tokens", None) if usage else None
        with self._lock:
            self.records.append(
                {
                    "Order": page_order,
                    "Call Type": call_type,
                    "Model": model,
                    "Prompt Tokens": prompt_tokens,
                    "Completion Tokens": completion_tokens,
                    "Total Tokens": total_tokens,
                }
            )
