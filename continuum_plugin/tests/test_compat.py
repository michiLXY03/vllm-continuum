import pytest

from continuum_vllm.compat import assert_compatible_vllm


@pytest.mark.parametrize("value", ["0.25.1", "0.25.1+empty", "0.25.1+ascend"])
def test_accepts_supported_release_and_local_versions(value: str) -> None:
    assert assert_compatible_vllm(value) == value


@pytest.mark.parametrize("value", ["0.25.0", "0.26.0", "dev", "0.25"])
def test_rejects_other_or_malformed_versions(value: str) -> None:
    with pytest.raises(RuntimeError, match="supports vLLM 0.25.1"):
        assert_compatible_vllm(value)
