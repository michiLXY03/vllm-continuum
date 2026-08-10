# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.v1.core.sched.continuum import ContinuumRequestMetadata

CONTINUUM_METADATA = {
    "job_id": "job-123",
    "last_func_call": "grep",
    "is_last_step": False,
    "this_func_call": "sed",
}


def test_chat_completion_continuum_metadata_reaches_sampling_params():
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        **CONTINUUM_METADATA,
    )

    sampling_params = request.to_sampling_params(
        max_tokens=16,
        default_sampling_params={},
    )

    assert sampling_params.extra_args == CONTINUUM_METADATA


def test_completion_continuum_metadata_reaches_sampling_params():
    request = CompletionRequest(
        model="test-model",
        prompt="hello",
        **CONTINUUM_METADATA,
    )

    sampling_params = request.to_sampling_params(max_tokens=16)

    assert sampling_params.extra_args == CONTINUUM_METADATA


def test_responses_continuum_metadata_reaches_sampling_params():
    request = ResponsesRequest(
        model="test-model",
        input="hello",
        **CONTINUUM_METADATA,
    )

    sampling_params = request.to_sampling_params(default_max_tokens=16)

    assert sampling_params.extra_args == CONTINUUM_METADATA


def test_continuum_metadata_can_be_read_from_request():
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        **CONTINUUM_METADATA,
    )
    sampling_params = request.to_sampling_params(
        max_tokens=16,
        default_sampling_params={},
    )
    scheduler_request = type(
        "SchedulerRequest",
        (),
        {"sampling_params": sampling_params},
    )()

    metadata = ContinuumRequestMetadata.from_request(scheduler_request)

    assert metadata == ContinuumRequestMetadata(**CONTINUUM_METADATA)
    assert metadata.enabled
