# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import re
from dataclasses import dataclass, replace
from typing import Any, Protocol

FIXED_TTL_SECONDS = 2.0


@dataclass(frozen=True, slots=True)
class ContinuumRequestMetadata:
    """Metadata used to associate requests from the same agent job."""

    job_id: str | None = None
    last_func_call: str | None = None
    is_last_step: bool | None = None
    this_func_call: str | None = None

    @classmethod
    def from_extra_args(
        cls, extra_args: dict[str, Any] | None
    ) -> "ContinuumRequestMetadata":
        if not extra_args:
            return cls()
        return cls(
            job_id=extra_args.get("job_id"),
            last_func_call=extra_args.get("last_func_call"),
            is_last_step=extra_args.get("is_last_step"),
            this_func_call=extra_args.get("this_func_call"),
        )

    @classmethod
    def from_request(cls, request: Any) -> "ContinuumRequestMetadata":
        sampling_params = getattr(request, "sampling_params", None)
        extra_args = getattr(sampling_params, "extra_args", None)
        return cls.from_extra_args(extra_args)

    @property
    def enabled(self) -> bool:
        return self.job_id is not None


@dataclass(frozen=True, slots=True)
class TTLDecision:
    """Result of deciding whether a completed request should remain pinned."""

    expires_at: float
    tool_name: str | None = None

    def is_active(self, now: float) -> bool:
        return self.expires_at > now


@dataclass(frozen=True, slots=True)
class PinnedRequest:
    """A finished request whose KV blocks are still owned by the scheduler."""

    job_id: str
    request: Any
    expires_at: float
    tool_name: str | None = None
    claimed_by: str | None = None


@dataclass(slots=True)
class ContinuumPinStats:
    """Local counters for the three normal ways a pin is released."""

    ttl_expirations: int = 0
    handoffs: int = 0
    pressure_unpins: int = 0


class PinManager:
    """Tracks at most one pinned request for each Continuum job."""

    def __init__(self) -> None:
        self._pins: dict[str, PinnedRequest] = {}

    def pin(
        self,
        job_id: str,
        request: Any,
        expires_at: float,
        tool_name: str | None = None,
    ) -> PinnedRequest | None:
        previous = self._pins.get(job_id)
        self._pins[job_id] = PinnedRequest(
            job_id=job_id,
            request=request,
            expires_at=expires_at,
            tool_name=tool_name,
            claimed_by=previous.claimed_by if previous is not None else None,
        )
        return previous

    def get(self, job_id: str) -> PinnedRequest | None:
        return self._pins.get(job_id)

    def pop(self, job_id: str) -> PinnedRequest | None:
        return self._pins.pop(job_id, None)

    def claim(self, job_id: str, request_id: str) -> PinnedRequest | None:
        pin = self._pins.get(job_id)
        if pin is None:
            return None
        if pin.claimed_by not in (None, request_id):
            return pin
        claimed = replace(pin, claimed_by=request_id)
        self._pins[job_id] = claimed
        return claimed

    def unclaim(self, job_id: str, request_id: str) -> PinnedRequest | None:
        pin = self._pins.get(job_id)
        if pin is None or pin.claimed_by != request_id:
            return pin
        unclaimed = replace(pin, claimed_by=None)
        self._pins[job_id] = unclaimed
        return unclaimed

    def handoff(self, job_id: str) -> PinnedRequest | None:
        return self._pins.pop(job_id, None)

    def expire(self, now: float) -> list[PinnedRequest]:
        expired = [
            pin
            for pin in self._pins.values()
            if pin.claimed_by is None and pin.expires_at <= now
        ]
        for pin in expired:
            del self._pins[pin.job_id]
        return expired

    def release_for_pressure(self) -> PinnedRequest | None:
        if not self._pins:
            return None
        pin = min(
            self._pins.values(),
            key=lambda item: (item.claimed_by is not None, item.expires_at),
        )
        del self._pins[pin.job_id]
        return pin

    def pop_all(self) -> list[PinnedRequest]:
        pins = list(self._pins.values())
        self._pins.clear()
        return pins

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._pins

    def __len__(self) -> int:
        return len(self._pins)


class TTLPolicy(Protocol):
    """Interface kept separate so the paper's estimator can be added later."""

    def on_request_arrival(
        self, metadata: ContinuumRequestMetadata, now: float
    ) -> None: ...

    def on_request_finished(
        self,
        metadata: ContinuumRequestMetadata,
        output_text: str | None,
        now: float,
    ) -> TTLDecision | None: ...


class BashToolCallParser:
    """Extract the command name from the prototype's single bash code block."""

    _ACTION_PATTERN = re.compile(r"```bash\s*\n(.*?)\n```", re.DOTALL)

    def parse(self, text: str) -> str | None:
        actions = self._ACTION_PATTERN.findall(text)
        if len(actions) != 1:
            return None
        words = actions[0].strip().split()
        return words[0] if words else None


class LegacyFixedTTLPolicy:
    """The open-source prototype's fixed two-second TTL estimator."""

    def __init__(
        self,
        ttl_seconds: float = FIXED_TTL_SECONDS,
        parser: BashToolCallParser | None = None,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.parser = parser or BashToolCallParser()
        self._last_completion: dict[str, tuple[float, str | None]] = {}
        self._tool_duration_total: dict[str, float] = {}
        self._tool_duration_count: dict[str, int] = {}

    def on_request_arrival(
        self, metadata: ContinuumRequestMetadata, now: float
    ) -> None:
        if metadata.job_id is None:
            return
        previous = self._last_completion.pop(metadata.job_id, None)
        if previous is None:
            return
        completed_at, tool_name = previous
        tool_name = metadata.last_func_call or tool_name
        if tool_name is None:
            return
        duration = max(0.0, now - completed_at)
        self._tool_duration_total[tool_name] = (
            self._tool_duration_total.get(tool_name, 0.0) + duration
        )
        self._tool_duration_count[tool_name] = (
            self._tool_duration_count.get(tool_name, 0) + 1
        )

    def on_request_finished(
        self,
        metadata: ContinuumRequestMetadata,
        output_text: str | None,
        now: float,
    ) -> TTLDecision | None:
        if metadata.job_id is None:
            return None

        tool_name = metadata.this_func_call
        if tool_name is None and output_text:
            tool_name = self.parser.parse(output_text)
        if metadata.is_last_step is True:
            self._last_completion.pop(metadata.job_id, None)
            return None
        self._last_completion[metadata.job_id] = (now, tool_name)
        if tool_name is None:
            return None
        if self.get_average_duration(tool_name) > self.ttl_seconds:
            return None
        return TTLDecision(expires_at=now + self.ttl_seconds, tool_name=tool_name)

    def get_average_duration(self, tool_name: str) -> float:
        count = self._tool_duration_count.get(tool_name, 0)
        if count == 0:
            return 0.0
        return self._tool_duration_total[tool_name] / count
