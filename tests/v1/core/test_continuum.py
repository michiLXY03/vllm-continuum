# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from vllm.v1.core.sched.continuum import (
    BashToolCallParser,
    ConstantReconstructionCostEstimator,
    ContinuumRequestMetadata,
    LegacyFixedTTLPolicy,
    MemoryfulnessEstimator,
    PaperTTLConfig,
    PaperTTLPolicy,
    PinManager,
    QuadraticReconstructionCostEstimator,
    SlidingWindowMean,
    ToolDurationHistory,
)
from vllm.v1.core.sched.continuum_scheduler import ContinuumSchedulerMixin
from vllm.v1.core.sched.request_queue import (
    ContinuumRequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.request import RequestStatus


@dataclass
class _Request:
    request_id: str


class _Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class _KVCacheManager:
    def __init__(self) -> None:
        self.freed: list[Any] = []

    def free(self, request: Any) -> None:
        self.freed.append(request)


class _RecordingReconstructionCost:
    def __init__(self, seconds: float = 2.0) -> None:
        self.seconds = seconds
        self.seen_token_counts: list[int] = []

    def estimate_seconds(self, num_context_tokens: int) -> float:
        self.seen_token_counts.append(num_context_tokens)
        return self.seconds


class _FixedMemoryfulness(MemoryfulnessEstimator):
    def __init__(self, value: float) -> None:
        super().__init__()
        self._value = value

    @property
    def value(self) -> float:
        return self._value


class _SchedulerBase:
    def __init__(self) -> None:
        model_config = SimpleNamespace(skip_tokenizer_init=True)
        self.vllm_config = SimpleNamespace(model_config=model_config)
        self.kv_cache_manager = _KVCacheManager()
        self.requests: dict[str, Any] = {}
        self.waiting = create_request_queue(SchedulingPolicy.CONTINUUM)
        self.skipped_waiting = create_request_queue(SchedulingPolicy.CONTINUUM)

    def add_request(self, request: Any) -> None:
        self.requests[request.request_id] = request
        self.waiting.add_request(request)

    def schedule(self) -> str:
        return "scheduled"

    def _free_request(self, request: Any, delay_free_blocks: bool = False) -> None:
        if request in self.waiting:
            self.waiting.remove_request(request)
        if not delay_free_blocks:
            self._free_blocks(request)

    def _free_blocks(self, request: Any) -> None:
        self.kv_cache_manager.free(request)
        del self.requests[request.request_id]

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        return True

    def shutdown(self) -> None:
        pass


class _Scheduler(ContinuumSchedulerMixin, _SchedulerBase):
    pass


def _continuum_request(
    request_id: str,
    *,
    job_id: str = "job",
    is_last_step: bool = False,
    this_func_call: str = "pytest",
    arrival_time: float = 0.0,
    num_tokens: int = 100,
    status: RequestStatus | None = None,
) -> Any:
    extra_args = {
        "job_id": job_id,
        "is_last_step": is_last_step,
        "this_func_call": this_func_call,
    }
    return SimpleNamespace(
        request_id=request_id,
        sampling_params=SimpleNamespace(extra_args=extra_args),
        output_token_ids=[],
        arrival_time=arrival_time,
        num_tokens=num_tokens,
        status=status,
    )


def test_pin_manager_replaces_and_expires_by_job() -> None:
    pins = PinManager()
    first = _Request("first")
    second = _Request("second")

    assert pins.pin("job", first, expires_at=2.0) is None
    replaced = pins.pin("job", second, expires_at=3.0)

    assert replaced is not None
    assert replaced.request is first
    assert pins.expire(2.9) == []
    assert [pin.request for pin in pins.expire(3.0)] == [second]
    assert len(pins) == 0


def test_claimed_pin_survives_ttl_until_handoff() -> None:
    pins = PinManager()
    request = _Request("finished")
    pins.pin("job", request, expires_at=2.0)

    claimed = pins.claim("job", "next-request")

    assert claimed is not None
    assert claimed.claimed_by == "next-request"
    assert pins.expire(3.0) == []
    assert pins.handoff("job") is claimed
    assert len(pins) == 0


def test_pressure_release_prefers_latest_program_arrival() -> None:
    pins = PinManager()
    older = _Request("older")
    newer = _Request("newer")
    pins.pin("older", older, expires_at=5.0, program_arrival=1.0)
    pins.pin("newer", newer, expires_at=2.0, program_arrival=2.0)
    pins.claim("newer", "next-request")

    released = pins.release_for_pressure()

    assert released is not None
    assert released.request is newer
    assert "older" in pins


def test_fixed_ttl_policy_uses_tool_duration() -> None:
    policy = LegacyFixedTTLPolicy(ttl_seconds=2.0)
    metadata = ContinuumRequestMetadata(job_id="job", this_func_call="pytest")

    first = policy.on_request_finished(metadata, output_text=None, now=10.0)
    assert first is not None
    assert first.expires_at == 12.0

    policy.on_request_arrival(metadata, now=13.0)
    second = policy.on_request_finished(metadata, output_text=None, now=14.0)

    assert policy.get_average_duration("pytest") == 3.0
    assert second is None


def test_fixed_ttl_policy_does_not_pin_last_step() -> None:
    policy = LegacyFixedTTLPolicy()
    metadata = ContinuumRequestMetadata(
        job_id="job", is_last_step=True, this_func_call="pytest"
    )

    assert policy.on_request_finished(metadata, output_text=None, now=10.0) is None


def test_paper_ttl_uses_cold_start_until_global_history_exceeds_k() -> None:
    config = PaperTTLConfig(
        history_threshold=2,
        cold_start_ttl_seconds=3.0,
        max_history_samples=10,
    )
    policy = PaperTTLPolicy(config=config)
    metadata = ContinuumRequestMetadata(job_id="job", this_func_call="pytest")

    decision = policy.on_request_finished(
        metadata, output_text=None, now=10.0, num_context_tokens=1000
    )

    assert decision is not None
    assert decision.ttl_seconds == 3.0
    assert decision.source == "cold_start"


def test_paper_ttl_switches_from_global_to_per_tool_history() -> None:
    config = PaperTTLConfig(history_threshold=2, max_history_samples=10)
    policy = PaperTTLPolicy(
        config=config,
        reconstruction_cost=ConstantReconstructionCostEstimator(10.0),
    )
    for duration in (1.0, 2.0, 4.0):
        policy.tool_history.observe("other", duration)
    metadata = ContinuumRequestMetadata(job_id="job", this_func_call="pytest")

    global_decision = policy.on_request_finished(
        metadata, output_text=None, now=10.0, num_context_tokens=1000
    )
    assert global_decision is not None
    assert global_decision.source == "global"

    for duration in (1.0, 2.0, 4.0):
        policy.tool_history.observe("pytest", duration)
    tool_decision = policy.on_request_finished(
        metadata, output_text=None, now=20.0, num_context_tokens=1000
    )
    assert tool_decision is not None
    assert tool_decision.source == "tool"


def test_paper_ttl_maximizes_empirical_utility_and_breaks_ties_shorter() -> None:
    config = PaperTTLConfig(history_threshold=0, max_history_samples=10)
    policy = PaperTTLPolicy(
        config=config,
        reconstruction_cost=ConstantReconstructionCostEstimator(10.0),
    )
    for duration in (1.0, 2.0, 4.0, 6.0, 12.0):
        policy.tool_history.observe("pytest", duration)
    metadata = ContinuumRequestMetadata(job_id="job", this_func_call="pytest")

    decision = policy.on_request_finished(
        metadata, output_text=None, now=10.0, num_context_tokens=1000
    )

    assert decision is not None
    assert decision.ttl_seconds == 2.0
    assert decision.finish_probability == 0.4
    assert decision.expected_utility == 2.0


def test_paper_ttl_returns_zero_decision_when_pinning_has_no_utility() -> None:
    config = PaperTTLConfig(history_threshold=0, max_history_samples=10)
    policy = PaperTTLPolicy(
        config=config,
        reconstruction_cost=ConstantReconstructionCostEstimator(0.0),
    )
    policy.tool_history.observe("pytest", 5.0)
    metadata = ContinuumRequestMetadata(job_id="job", this_func_call="pytest")

    decision = policy.on_request_finished(
        metadata, output_text=None, now=10.0, num_context_tokens=1000
    )

    assert decision is not None
    assert decision.ttl_seconds == 0.0
    assert decision.expected_utility == 0.0


def test_paper_ttl_uses_queue_delay_and_memoryfulness_in_utility() -> None:
    config = PaperTTLConfig(history_threshold=0, max_history_samples=10)
    policy = PaperTTLPolicy(
        config=config,
        reconstruction_cost=ConstantReconstructionCostEstimator(0.0),
    )
    policy.tool_history.observe("pytest", 5.0)
    metadata = ContinuumRequestMetadata(job_id="job", this_func_call="pytest")

    without_queue_delay = policy.on_request_finished(
        metadata, output_text=None, now=10.0
    )
    assert without_queue_delay is not None
    assert without_queue_delay.ttl_seconds == 0.0

    policy.observe_queue_delay(10.0)
    with_memoryfulness = policy.on_request_finished(
        metadata, output_text=None, now=20.0
    )
    assert with_memoryfulness is not None
    assert with_memoryfulness.ttl_seconds == 5.0
    assert with_memoryfulness.expected_utility == 5.0

    policy.memoryfulness = _FixedMemoryfulness(0.0)
    memoryless = policy.on_request_finished(metadata, output_text=None, now=30.0)
    assert memoryless is not None
    assert memoryless.ttl_seconds == 0.0


def test_paper_ttl_public_defaults_match_paper_and_open_example() -> None:
    config = PaperTTLConfig()

    assert config.history_threshold == 100
    assert config.cold_start_ttl_seconds == 2.0
    assert config.queue_delay_window_size == 100


def test_tool_duration_is_recorded_on_next_request_arrival() -> None:
    policy = PaperTTLPolicy()
    finished = ContinuumRequestMetadata(job_id="job", this_func_call="pytest")
    returned = ContinuumRequestMetadata(job_id="job", last_func_call="pytest")
    policy.on_request_finished(finished, output_text=None, now=10.0)

    policy.on_request_arrival(returned, now=13.5)

    assert policy.tool_history.tool_samples("pytest") == (3.5,)


def test_queue_delay_and_memoryfulness_estimators() -> None:
    queue_delay = SlidingWindowMean(window_size=2)
    queue_delay.observe(2.0)
    queue_delay.observe(4.0)
    queue_delay.observe(6.0)
    assert queue_delay.value == 5.0

    memoryfulness = MemoryfulnessEstimator()
    memoryfulness.observe_program(4)
    assert memoryfulness.value == 1.0
    assert memoryfulness.sample_count == 4


def test_reconstruction_cost_estimators() -> None:
    assert ConstantReconstructionCostEstimator(3.0).estimate_seconds(1000) == 3.0
    quadratic = QuadraticReconstructionCostEstimator(
        quadratic=0.001, linear=0.1, constant=1.0
    )
    assert quadratic.estimate_seconds(10) == 2.1


def test_tool_duration_finish_probability() -> None:
    samples = (1.0, 2.0, 4.0, 6.0, 12.0)

    assert ToolDurationHistory.finish_probability(samples, 5.0) == 0.6


def test_bash_tool_call_parser_matches_prototype_format() -> None:
    parser = BashToolCallParser()

    assert parser.parse("Run:\n```bash\npytest tests/unit\n```") == "pytest"
    assert parser.parse("No tool call") is None
    assert parser.parse("```bash\none\n```\n```bash\ntwo\n```") is None


def test_scheduler_keeps_kv_until_ttl_expires() -> None:
    clock = _Clock(10.0)
    scheduler = _Scheduler(continuum_clock=clock)
    request = _continuum_request("request")

    scheduler.add_request(request)
    scheduler._free_request(request)

    assert scheduler.kv_cache_manager.freed == []
    assert request.request_id not in scheduler.requests
    assert len(scheduler._continuum_pins) == 1

    clock.now = 11.99
    assert scheduler.schedule() == "scheduled"
    assert scheduler.kv_cache_manager.freed == []

    clock.now = 12.0
    scheduler.schedule()
    assert scheduler.kv_cache_manager.freed == [request]
    assert len(scheduler._continuum_pins) == 0


def test_scheduler_releases_last_step_immediately() -> None:
    scheduler = _Scheduler(continuum_clock=_Clock(10.0))
    request = _continuum_request("request", is_last_step=True)

    scheduler.add_request(request)
    scheduler._free_request(request)

    assert scheduler.kv_cache_manager.freed == [request]
    assert len(scheduler._continuum_pins) == 0


def test_continuum_queue_prioritizes_pinned_job_then_job_fcfs() -> None:
    scheduler = _Scheduler(continuum_clock=_Clock(10.0))
    older_job_later_request = _continuum_request(
        "old-second", job_id="old", arrival_time=4.0
    )
    older_job_first_request = _continuum_request(
        "old-first", job_id="old", arrival_time=1.0
    )
    pinned_job_request = _continuum_request("pinned", job_id="pinned", arrival_time=3.0)

    scheduler.add_request(older_job_first_request)
    scheduler.add_request(older_job_later_request)
    scheduler.add_request(pinned_job_request)
    assert isinstance(scheduler.waiting, ContinuumRequestQueue)
    assert scheduler.waiting.peek_request() is older_job_first_request

    scheduler._continuum_pins.pin("pinned", _Request("finished"), expires_at=12.0)
    assert scheduler.waiting.pop_request() is pinned_job_request
    assert scheduler.waiting.pop_request() is older_job_first_request
    assert scheduler.waiting.pop_request() is older_job_later_request


def test_continuum_queue_prioritizes_preempted_request_before_pin() -> None:
    scheduler = _Scheduler(continuum_clock=_Clock(10.0))
    pinned = _continuum_request("pinned", job_id="pinned", arrival_time=1.0)
    preempted = _continuum_request(
        "preempted",
        job_id="preempted",
        arrival_time=2.0,
        status=RequestStatus.PREEMPTED,
    )
    scheduler.add_request(pinned)
    scheduler.add_request(preempted)
    scheduler._continuum_pins.pin("pinned", _Request("finished"), expires_at=12.0)

    assert scheduler.waiting.pop_request() is preempted
    assert scheduler.waiting.pop_request() is pinned


def test_scheduler_hands_off_pin_after_new_request_allocation() -> None:
    scheduler = _Scheduler(continuum_clock=_Clock(10.0))
    old_request = _Request("finished")
    scheduler._continuum_pins.pin("job", old_request, expires_at=12.0)
    next_request = _continuum_request("next", job_id="job", arrival_time=11.0)

    scheduler.add_request(next_request)
    pin = scheduler._continuum_pins.get("job")
    assert pin is not None
    assert pin.claimed_by == next_request.request_id

    scheduler._on_waiting_request_allocated(next_request)

    assert scheduler.kv_cache_manager.freed == [old_request]
    assert len(scheduler._continuum_pins) == 0
    assert scheduler._continuum_pin_stats.handoffs == 1


def test_scheduler_does_not_claim_an_already_expired_pin() -> None:
    clock = _Clock(10.0)
    scheduler = _Scheduler(continuum_clock=clock)
    old_request = _Request("finished")
    scheduler._continuum_pins.pin("job", old_request, expires_at=11.0)
    clock.now = 12.0

    scheduler.add_request(_continuum_request("next", job_id="job"))

    assert scheduler.kv_cache_manager.freed == [old_request]
    assert len(scheduler._continuum_pins) == 0
    assert scheduler._continuum_pin_stats.ttl_expirations == 1


def test_scheduler_releases_pin_on_allocation_pressure() -> None:
    scheduler = _Scheduler(continuum_clock=_Clock(10.0))
    old_request = _Request("finished")
    scheduler._continuum_pins.pin("job", old_request, expires_at=12.0)

    assert scheduler._handle_kv_allocation_failure(_Request("waiting"))
    assert scheduler.kv_cache_manager.freed == [old_request]
    assert scheduler._continuum_pin_stats.pressure_unpins == 1
    assert not scheduler._handle_kv_allocation_failure(_Request("waiting"))


def test_scheduler_uses_paper_ttl_policy_by_default() -> None:
    scheduler = _Scheduler(continuum_clock=_Clock(10.0))

    assert isinstance(scheduler._continuum_ttl_policy, PaperTTLPolicy)


def test_scheduler_feeds_tool_duration_and_context_tokens_to_policy() -> None:
    clock = _Clock(10.0)
    reconstruction_cost = _RecordingReconstructionCost()
    policy = PaperTTLPolicy(
        config=PaperTTLConfig(history_threshold=0, max_history_samples=10),
        reconstruction_cost=reconstruction_cost,
    )
    policy.tool_history.observe("other", 1.0)
    scheduler = _Scheduler(
        continuum_clock=clock,
        continuum_ttl_policy=policy,
    )
    first = _continuum_request("first", job_id="job", num_tokens=2048)
    scheduler.add_request(first)
    scheduler._free_request(first)

    decision = scheduler._continuum_pins.get("job")
    assert decision is not None
    clock.now = 13.5
    scheduler.add_request(_continuum_request("second", job_id="job"))

    assert policy.tool_history.tool_samples("pytest") == (3.5,)
    assert reconstruction_cost.seen_token_counts == [2048]


def test_scheduler_observes_queue_delay_after_zero_ttl() -> None:
    config = PaperTTLConfig(history_threshold=0, max_history_samples=10)
    policy = PaperTTLPolicy(
        config=config,
        reconstruction_cost=ConstantReconstructionCostEstimator(0.0),
    )
    policy.tool_history.observe("pytest", 5.0)
    clock = _Clock(10.0)
    scheduler = _Scheduler(
        continuum_clock=clock,
        continuum_ttl_policy=policy,
    )
    first = _continuum_request("first", job_id="job")
    scheduler.add_request(first)
    scheduler._free_request(first)
    assert "job" in scheduler._continuum_evicted_jobs

    clock.now = 12.0
    second = _continuum_request("second", job_id="job")
    scheduler.add_request(second)
    clock.now = 15.0
    scheduler._on_waiting_request_allocated(second)

    assert policy.queue_delay.value == 3.0


def test_scheduler_observes_program_turns_on_last_step() -> None:
    policy = PaperTTLPolicy()
    scheduler = _Scheduler(
        continuum_clock=_Clock(10.0),
        continuum_ttl_policy=policy,
    )
    scheduler.add_request(_continuum_request("first", job_id="job"))
    scheduler.add_request(_continuum_request("second", job_id="job"))
    last = _continuum_request("last", job_id="job", is_last_step=True)
    scheduler.add_request(last)

    scheduler._free_request(last)

    assert policy.memoryfulness.sample_count == 3
