# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import re
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import sqrt
from typing import Any, Literal, Protocol

FIXED_TTL_SECONDS = 2.0
TTLSource = Literal["legacy", "cold_start", "global", "tool"]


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
    ttl_seconds: float = 0.0
    source: TTLSource = "legacy"
    finish_probability: float | None = None
    expected_utility: float | None = None

    def is_active(self, now: float) -> bool:
        return self.expires_at > now


@dataclass(frozen=True, slots=True)
class PinnedRequest:
    """A finished request whose KV blocks are still owned by the scheduler."""

    job_id: str
    request: Any
    expires_at: float
    program_arrival: float = 0.0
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
        program_arrival: float = 0.0,
        tool_name: str | None = None,
    ) -> PinnedRequest | None:
        previous = self._pins.get(job_id)
        self._pins[job_id] = PinnedRequest(
            job_id=job_id,
            request=request,
            expires_at=expires_at,
            program_arrival=program_arrival,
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
        pin = max(
            self._pins.values(),
            key=lambda item: (item.program_arrival, item.expires_at, item.job_id),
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
        num_context_tokens: int = 0,
    ) -> TTLDecision | None: ...

    def observe_queue_delay(self, queue_delay: float) -> None: ...

    def observe_program(self, num_turns: int) -> None: ...


class ReconstructionCostEstimator(Protocol):
    """Estimates the paper's Prefill-Reload cost in seconds."""

    def estimate_seconds(self, num_context_tokens: int) -> float: ...


@dataclass(frozen=True, slots=True)
class ConstantReconstructionCostEstimator:
    """Fallback used until a hardware/model profile is available."""

    seconds: float = FIXED_TTL_SECONDS

    def __post_init__(self) -> None:
        if self.seconds < 0:
            raise ValueError("reconstruction cost must be non-negative")

    def estimate_seconds(self, num_context_tokens: int) -> float:
        return self.seconds


@dataclass(frozen=True, slots=True)
class QuadraticReconstructionCostEstimator:
    """Evaluates the quadratic curve fitted by the paper's offline profile."""

    quadratic: float
    linear: float
    constant: float

    def estimate_seconds(self, num_context_tokens: int) -> float:
        tokens = max(0, num_context_tokens)
        estimate = self.quadratic * tokens**2 + self.linear * tokens + self.constant
        return max(0.0, estimate)


class SlidingWindowMean:
    """O(1) sliding-window average used for the queueing delay T."""

    def __init__(self, window_size: int, initial_value: float = 0.0) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self._values: deque[float] = deque()
        self._window_size = window_size
        self._total = 0.0
        self._initial_value = initial_value

    def observe(self, value: float) -> None:
        if value < 0:
            raise ValueError("observed value must be non-negative")
        if len(self._values) == self._window_size:
            self._total -= self._values.popleft()
        self._values.append(value)
        self._total += value

    @property
    def value(self) -> float:
        if not self._values:
            return self._initial_value
        return self._total / len(self._values)

    def __len__(self) -> int:
        return len(self._values)


class MemoryfulnessEstimator:
    """Online estimator for eta = -Corr(k, N-k)."""

    def __init__(self, initial_value: float = 1.0) -> None:
        self._initial_value = initial_value
        self._count = 0
        self._sum_x = 0.0
        self._sum_y = 0.0
        self._sum_x2 = 0.0
        self._sum_y2 = 0.0
        self._sum_xy = 0.0

    def observe_program(self, num_turns: int) -> None:
        if num_turns <= 0:
            return
        for completed_turns in range(1, num_turns + 1):
            remaining_turns = num_turns - completed_turns
            self._observe(completed_turns, remaining_turns)

    def _observe(self, completed_turns: int, remaining_turns: int) -> None:
        x = float(completed_turns)
        y = float(remaining_turns)
        self._count += 1
        self._sum_x += x
        self._sum_y += y
        self._sum_x2 += x * x
        self._sum_y2 += y * y
        self._sum_xy += x * y

    @property
    def value(self) -> float:
        if self._count < 2:
            return self._initial_value
        covariance = self._count * self._sum_xy - self._sum_x * self._sum_y
        variance_x = self._count * self._sum_x2 - self._sum_x**2
        variance_y = self._count * self._sum_y2 - self._sum_y**2
        denominator = sqrt(max(0.0, variance_x * variance_y))
        if denominator == 0:
            return self._initial_value
        eta = -covariance / denominator
        return min(1.0, max(-1.0, eta))

    @property
    def sample_count(self) -> int:
        return self._count


class ToolDurationHistory:
    """Bounded global and per-tool execution-time histories."""

    def __init__(self, max_samples: int) -> None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self._max_samples = max_samples
        self._global: deque[float] = deque(maxlen=max_samples)
        self._by_tool: defaultdict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=max_samples)
        )

    def observe(self, tool_name: str, duration: float) -> None:
        duration = max(0.0, duration)
        self._global.append(duration)
        self._by_tool[tool_name].append(duration)

    @property
    def global_count(self) -> int:
        return len(self._global)

    def tool_count(self, tool_name: str) -> int:
        return len(self._by_tool.get(tool_name, ()))

    def global_samples(self) -> tuple[float, ...]:
        return tuple(self._global)

    def tool_samples(self, tool_name: str) -> tuple[float, ...]:
        return tuple(self._by_tool.get(tool_name, ()))

    @staticmethod
    def finish_probability(samples: Sequence[float], ttl_seconds: float) -> float:
        if not samples:
            return 0.0
        ordered = sorted(samples)
        return bisect_right(ordered, ttl_seconds) / len(ordered)


@dataclass(frozen=True, slots=True)
class PaperTTLConfig:
    """Public and fallback parameters for the paper TTL policy."""

    history_threshold: int = 100
    cold_start_ttl_seconds: float = FIXED_TTL_SECONDS
    max_history_samples: int = 4096
    queue_delay_window_size: int = 100

    def __post_init__(self) -> None:
        if self.history_threshold < 0:
            raise ValueError("history_threshold must be non-negative")
        if self.cold_start_ttl_seconds < 0:
            raise ValueError("cold_start_ttl_seconds must be non-negative")
        if self.max_history_samples <= self.history_threshold:
            raise ValueError("max_history_samples must exceed history_threshold")
        if self.queue_delay_window_size <= 0:
            raise ValueError("queue_delay_window_size must be positive")


class PaperTTLPolicy:
    """Continuum's utility model from paper Sections 4.1 and 4.2."""

    def __init__(
        self,
        config: PaperTTLConfig | None = None,
        reconstruction_cost: ReconstructionCostEstimator | None = None,
        parser: "BashToolCallParser | None" = None,
    ) -> None:
        self.config = config or PaperTTLConfig()
        self.reconstruction_cost = (
            reconstruction_cost or ConstantReconstructionCostEstimator()
        )
        self.parser = parser or BashToolCallParser()
        self.tool_history = ToolDurationHistory(self.config.max_history_samples)
        self.queue_delay = SlidingWindowMean(
            self.config.queue_delay_window_size, initial_value=0.0
        )
        self.memoryfulness = MemoryfulnessEstimator(initial_value=1.0)
        self._pending_tools: dict[str, tuple[float, str | None]] = {}

    def on_request_arrival(
        self, metadata: ContinuumRequestMetadata, now: float
    ) -> None:
        if metadata.job_id is None:
            return
        previous = self._pending_tools.pop(metadata.job_id, None)
        if previous is None:
            return
        finished_at, parsed_tool = previous
        tool_name = metadata.last_func_call or parsed_tool
        if tool_name is not None:
            self.tool_history.observe(tool_name, max(0.0, now - finished_at))

    def on_request_finished(
        self,
        metadata: ContinuumRequestMetadata,
        output_text: str | None,
        now: float,
        num_context_tokens: int = 0,
    ) -> TTLDecision | None:
        if metadata.job_id is None:
            return None

        tool_name = metadata.this_func_call
        if tool_name is None and output_text:
            tool_name = self.parser.parse(output_text)
        if metadata.is_last_step is True:
            self._pending_tools.pop(metadata.job_id, None)
            return None

        self._pending_tools[metadata.job_id] = (now, tool_name)
        if tool_name is None:
            return None

        ttl_seconds, source, probability, utility = self._select_ttl(
            tool_name, num_context_tokens
        )
        return TTLDecision(
            expires_at=now + ttl_seconds,
            tool_name=tool_name,
            ttl_seconds=ttl_seconds,
            source=source,
            finish_probability=probability,
            expected_utility=utility,
        )

    def _select_ttl(
        self, tool_name: str, num_context_tokens: int
    ) -> tuple[float, TTLSource, float | None, float | None]:
        if self.tool_history.global_count <= self.config.history_threshold:
            return (
                self.config.cold_start_ttl_seconds,
                "cold_start",
                None,
                None,
            )

        if self.tool_history.tool_count(tool_name) <= self.config.history_threshold:
            source: TTLSource = "global"
            samples = self.tool_history.global_samples()
        else:
            source = "tool"
            samples = self.tool_history.tool_samples(tool_name)

        benefit_seconds = (
            self.queue_delay.value * self.memoryfulness.value
            + self.reconstruction_cost.estimate_seconds(num_context_tokens)
        )
        ttl_seconds, probability, utility = self._maximize_utility(
            samples, benefit_seconds
        )
        return ttl_seconds, source, probability, utility

    @staticmethod
    def _maximize_utility(
        samples: Sequence[float], benefit_seconds: float
    ) -> tuple[float, float, float]:
        ordered = sorted(max(0.0, sample) for sample in samples)
        if not ordered:
            return 0.0, 0.0, 0.0

        candidates = sorted({0.0, *ordered})
        best_ttl = 0.0
        best_probability = bisect_right(ordered, 0.0) / len(ordered)
        best_utility = best_probability * benefit_seconds
        for ttl_seconds in candidates[1:]:
            probability = bisect_right(ordered, ttl_seconds) / len(ordered)
            utility = probability * benefit_seconds - ttl_seconds
            if utility > best_utility:
                best_ttl = ttl_seconds
                best_probability = probability
                best_utility = utility
        return best_ttl, best_probability, best_utility

    def observe_queue_delay(self, queue_delay: float) -> None:
        self.queue_delay.observe(queue_delay)

    def observe_program(self, num_turns: int) -> None:
        self.memoryfulness.observe_program(num_turns)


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
        num_context_tokens: int = 0,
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
        return TTLDecision(
            expires_at=now + self.ttl_seconds,
            tool_name=tool_name,
            ttl_seconds=self.ttl_seconds,
        )

    def observe_queue_delay(self, queue_delay: float) -> None:
        pass

    def observe_program(self, num_turns: int) -> None:
        pass

    def get_average_duration(self, tool_name: str) -> float:
        count = self._tool_duration_count.get(tool_name, 0)
        if count == 0:
            return 0.0
        return self._tool_duration_total[tool_name] / count
