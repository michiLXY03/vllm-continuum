# Continuum TTL plugin for vLLM 0.25.1

This package adds Continuum's paper TTL policy to an existing vLLM 0.25.1
installation. It does not replace files under `site-packages/vllm` and does not
compile native code.

## What it changes

- Loads a custom scheduler through vLLM's `--scheduler-cls` option.
- Reads agent metadata from vLLM's native `vllm_xargs` request field.
- Keeps completed request KV blocks referenced until TTL expiry, handoff to the
  next turn, or memory pressure.
- Prioritizes preempted requests, then requests with a claimed pin, then
  program-level FCFS.
- Computes TTL using the empirical utility model described in the Continuum
  paper.

The plugin targets vLLM `0.25.1`, including local wheel versions such as
`0.25.1+empty`. It fails fast on another vLLM release because Scheduler is an
internal API.

## Offline editable install

The target image must already contain vLLM 0.25.1 and its matching device
plugin. From the repository root:

```bash
uv pip install --system -e ./continuum_plugin --no-deps --no-build-isolation
```

The same command can be run with the environment's Python through `uv`; no
dependency download or vLLM build is performed.

## Start vLLM

Use the async scheduler when vLLM async scheduling is enabled:

```bash
vllm serve MODEL \
  --scheduler-cls continuum_vllm.scheduler.AsyncContinuumScheduler \
  --enable-prefix-caching
```

For a deployment that explicitly disables async scheduling:

```bash
vllm serve MODEL \
  --no-async-scheduling \
  --scheduler-cls continuum_vllm.scheduler.ContinuumScheduler \
  --enable-prefix-caching
```

## Request metadata

Send stable `job_id` values for all turns of one agent program. Boolean values
are encoded as `0` or `1` because `vllm_xargs` accepts scalar strings and
numbers.

```json
{
  "model": "MODEL",
  "messages": [{"role": "user", "content": "Run the tests"}],
  "vllm_xargs": {
    "job_id": "agent-001",
    "this_func_call": "pytest",
    "is_last_step": 0
  }
}
```

On the next turn, reuse `job_id` and pass the completed tool name:

```json
{
  "vllm_xargs": {
    "job_id": "agent-001",
    "last_func_call": "pytest",
    "is_last_step": 1
  }
}
```

If `this_func_call` is omitted, the default parser recognizes one fenced
`bash` block in the generated text. Explicit metadata is recommended for other
tool-call formats.
