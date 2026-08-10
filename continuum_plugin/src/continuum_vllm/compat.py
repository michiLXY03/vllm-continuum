"""Runtime compatibility checks for vLLM internal APIs."""

from importlib.metadata import PackageNotFoundError, version

SUPPORTED_VLLM_RELEASE = (0, 25, 1)


def assert_compatible_vllm(installed_version: str | None = None) -> str:
    """Fail before loading private scheduler APIs from another vLLM release."""
    if installed_version is None:
        try:
            installed_version = version("vllm")
        except PackageNotFoundError as exc:
            raise RuntimeError("continuum-vllm requires vLLM 0.25.1") from exc

    release = _release_tuple(installed_version)
    if release != SUPPORTED_VLLM_RELEASE:
        expected = ".".join(str(part) for part in SUPPORTED_VLLM_RELEASE)
        raise RuntimeError(
            f"continuum-vllm supports vLLM {expected}, found {installed_version}"
        )
    return installed_version


def _release_tuple(value: str) -> tuple[int, int, int] | None:
    public = value.split("+", maxsplit=1)[0]
    parts = public.split(".")
    if len(parts) < 3:
        return None
    try:
        return tuple(int(part) for part in parts[:3])
    except ValueError:
        return None
