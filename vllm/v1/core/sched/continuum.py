# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any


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
