# Continuum 移植到 vLLM 0.23.0 的设计

## 先说结论

新分支 `continuum-v0.23.0` 直接基于官方 `v0.23.0`，不把旧仓库的
`scheduler.py` 整体搬过来。移植时把 Continuum 做成独立 Scheduler，原版
Scheduler 只增加几个通用扩展点。这样既能保留旧版能力，也能继续跟随
vLLM 0.23.0 的异步调度、KV Connector 和混合 KV Cache 流程。

第一版继续使用旧代码里的固定 2 秒 TTL，只验证机制是否正确。同事的未开源
TTL 预测实现后续通过 `TTLPolicy` 接口接入，不需要再次修改 Scheduler 主流程。

本阶段不使用 `resumable request`，也不接 Jiuwen 的双队列。

## 旧版到底做了什么

旧实现包含四块真正需要保留的行为。

| 能力 | 旧版做法 | 新版需要保留的结果 |
| --- | --- | --- |
| 识别同一个 Agent 任务 | 请求携带 `job_id` | 不同 HTTP 请求可以按 `job_id` 关联 |
| 判断是否需要继续保留 | `is_last_step` 加工具调用解析 | 最后一步立即释放，可能有后续步骤时才 pin |
| 保留 KV Cache | 请求结束时跳过 `kv_cache_manager.free()` | TTL 内 Block 的引用计数不归零，不进入空闲队列 |
| 优先执行后续请求 | pinned job 优先，其余按 job 首次到达时间排队 | 后续请求尽快取得已保留的 KV，减少 pin 的占用时间 |

旧版大致流程如下：

```text
请求 A(job-1) 生成结束
        |
        +-- is_last_step=true --> 原生 free
        |
        +-- 识别到工具调用 --> 保存 Request A 和过期时间
                               不执行 KV free

请求 B(job-1) 到达
        |
        +-- 因为 job-1 有 pin，优先调度 B
        +-- B 通过 Prefix Cache 命中 A 的前缀 Block
        +-- 后续再解除 A 对这些 Block 的旧引用
```

### 一个需要修正的认识

旧源码不是无条件硬保留到 TTL。正常情况下，Block 会一直保留；但当
`allocate_slots()` 因为空间不足而失败时，旧 Scheduler 会选择一个 pinned
Request 提前释放，避免调度完全卡住。

新版保留这个实际行为：

```text
正常情况：TTL 内不释放
显存不足：允许解除一个 pin，然后重新尝试分配
```

同时增加指标记录 `pressure_unpin`，这样能区分正常过期和内存压力造成的提前释放。

## 新版怎么放这些代码

### 1. 请求元数据继续兼容旧接口

客户端请求格式保持不变：

```json
{
  "job_id": "job-123",
  "is_last_step": false,
  "last_func_call": "grep",
  "this_func_call": null
}
```

三个 OpenAI 协议类把这些字段放入现有的 `SamplingParams.extra_args`。Scheduler
读取 `extra_args` 并生成 `ContinuumRequestMetadata`，不再给 vLLM 的 `Request`
类直接增加四个零散字段。

这样能保留旧客户端调用方式，同时把 Continuum 元数据限制在自己的模块里。

### 2. 同时支持同步和异步 Scheduler

新增一个共享 Mixin 和两个 Scheduler 类：

```python
class ContinuumScheduler(ContinuumSchedulerMixin, Scheduler):
    pass


class AsyncContinuumScheduler(ContinuumSchedulerMixin, AsyncScheduler):
    pass
```

当启动参数使用 `--scheduling-policy continuum` 时：

```text
async_scheduling=false --> ContinuumScheduler
async_scheduling=true  --> AsyncContinuumScheduler
```

这一步很重要。直接让 Continuum Scheduler 继承同步 `Scheduler`，会绕过
0.23.0 的 `AsyncScheduler` 行为，线上开启异步调度时可能出现占位 token 和
KV Cache 状态不一致。

### 3. PinManager 只管理生命周期

`PinManager` 保存：

```text
job_id -> {
    request,
    expires_at,
    ttl,
    tool_name,
    state
}
```

它提供五个动作：

```text
pin(request)            请求结束后建立 pin
expire(now)             清理已过期 pin
claim(job_id)           后续请求到达，声明准备接管旧 KV
handoff(job_id)         后续请求取得 Block 后，释放旧 Request 的引用
release_for_pressure()  空间不足时提前释放一个 pin
```

时间统一使用 `time.monotonic()`，测试时可以注入 fake clock。

### 4. TTL 算法独立出来

Scheduler 只调用接口：

```python
class TTLPolicy(Protocol):
    def get_ttl(self, request, metadata, now: float) -> float:
        ...
```

第一版提供 `LegacyFixedTTLPolicy`：

```text
is_last_step=true          -> 0 秒，不 pin
没有识别到工具调用          -> 0 秒，不 pin
识别到工具调用且预计不超过阈值 -> 2 秒
```

同事的实现以后只需要实现 `get_ttl()`。Scheduler、PinManager 和测试用例都不用改。

## Scheduler 的修改点

不复制整个 `schedule()`，只给原版 Scheduler 增加以下扩展点。默认实现都是
no-op，因此使用 `fcfs` 或 `priority` 时行为不变。

### 调度开始

```python
self._on_schedule_start()
```

Continuum 在这里清理过期 pin。若同一 job 的后续请求已经在等待，则先把 pin
标记为 claimed，保留到新请求完成 KV 分配，避免 TTL 恰好在交接时到期。

### Block 分配失败

```python
if new_blocks is None and self._on_allocation_failure(request):
    continue  # 释放一个 pin 后重试
```

Continuum 在这里执行 `release_for_pressure()`；普通 Scheduler 返回 `False`，
继续走 vLLM 原有的 preempt 或等待逻辑。

### 新请求获得 Block

```python
self._on_request_allocated(request)
```

如果这是某个 pinned job 的后续请求，此时 Prefix Cache 已经完成匹配和引用计数
增加，可以安全释放旧 Request 的引用。顺序必须是“新请求先取得，旧请求再释放”。

### 请求最终释放

Continuum 覆盖 `_free_blocks()`：

```text
TTL=0     -> 调用原版 _free_blocks()
TTL>0     -> 放入 PinManager，不调用 kv_cache_manager.free()
Connector -> 仍先完成 vLLM 原生 connector_finished 流程
```

把 pin 放在 `_free_blocks()` 而不是 `_free_request()`，可以保留 0.23.0 的
KV Connector 延迟释放语义。

## 等待队列怎么保留旧行为

新增 `ContinuumRequestQueue`，每次取请求时动态计算优先级：

```text
第一关键字：job 是否有可用 pin，有 pin 的在前
第二关键字：job 第一次进入系统的时间
第三关键字：当前请求到达时间
```

例子：

```text
当前等待：A2、B1、C1
已有 pin：job-A
job 首次到达：B=10:00，A=10:01，C=10:02

调度顺序：A2 -> B1 -> C1
```

A2 虽然不是最早到达，但它能立即复用 pinned KV，所以先执行。A 没有 pin 后，
其余请求继续按 job 级 FCFS 排序。

## 预计修改的文件

### 新增文件

| 文件 | 作用 |
| --- | --- |
| `vllm/v1/core/sched/continuum.py` | Metadata、PinManager、TTLPolicy、固定 TTL 实现 |
| `vllm/v1/core/sched/continuum_scheduler.py` | 同步和异步 Continuum Scheduler |
| `tests/v1/core/test_continuum_scheduler.py` | pin、过期、交接、优先级、压力释放测试 |
| `tests/entrypoints/openai/test_continuum_protocol.py` | 请求字段透传测试 |

### 修改文件

| 文件 | 修改内容 |
| --- | --- |
| `vllm/config/scheduler.py` | 增加 `continuum` 策略，并根据异步开关选择 Scheduler 类 |
| `vllm/v1/core/sched/request_queue.py` | 增加 `ContinuumRequestQueue` |
| `vllm/v1/core/sched/scheduler.py` | 增加调度开始、分配失败、分配成功三个 no-op 扩展点 |
| `vllm/entrypoints/openai/chat_completion/protocol.py` | 兼容旧版 Continuum 请求字段 |
| `vllm/entrypoints/openai/completion/protocol.py` | 兼容 Completion 请求字段 |
| `vllm/entrypoints/openai/responses/protocol.py` | 兼容 Responses 请求字段 |

### 不需要修改

```text
vllm/v1/core/kv_cache_manager.py
vllm/v1/core/kv_cache_utils.py
NPU/GPU Worker
Attention Backend
模型执行和算子代码
```

Continuum 仍然利用 `Request` 对 Block 的引用计数完成 pin，不改 KV Cache 的物理
存储，也不增加 NPU 算子。

## 前后功能怎么验收

| 场景 | 旧版结果 | 0.23.0 移植版要求 |
| --- | --- | --- |
| `is_last_step=true` | 正常释放 | 正常释放，空闲 Block 数恢复 |
| 工具调用后 0.5 秒返回 | KV 保留 | 后续请求命中相同前缀 Block |
| 工具调用后超过 2 秒返回 | KV 过期 | 旧引用释放，按普通 Prefix Cache 处理 |
| pinned job 和普通 job 同时等待 | pinned job 优先 | 调度顺序一致 |
| 多个普通 job 等待 | job 级 FCFS | 调度顺序一致 |
| KV 空间不足 | 可提前解除 pin | 记录 `pressure_unpin` 后重新分配，不死锁 |
| KV Connector 延迟发送 | 发送完成后再处理 Block | 不提前 pin 或 free |
| 异步调度开启 | 旧版覆盖不足 | 使用 `AsyncContinuumScheduler`，输出与原版一致 |
| Continuum 关闭 | 原版行为 | `fcfs`、`priority` 的测试结果和性能不变 |

另外需要在 `vllm-ascend` 的线上同版本环境跑以下验证：

```text
1. 固定提示词连续两轮，核对 prefix cache hit token 数
2. 工具等待时间分别为 0.5 秒和 3 秒，核对命中与过期
3. 高并发压满 KV Cache，核对 pressure_unpin 和服务是否继续前进
4. 连续运行 24 小时，核对 Block 引用、显存和 pinned 数量是否回落
5. 对比关闭 Continuum 时的输出，确认 tool call 和流式输出没有变化
```

## 实现顺序

建议按四个独立提交完成：

```text
1. protocol + metadata + 配置入口
2. PinManager + 固定 TTL + 完成/过期释放
3. ContinuumRequestQueue + KV 交接 + 内存压力回退
4. 同步/异步测试 + vllm-ascend 集成验证
```

前三步先在 CPU Fake Scheduler 测试，不依赖 NPU。第四步再进入
`vllm==0.23.0+empty` 和对应 `vllm-ascend` 环境，定位问题时更容易区分是
Scheduler 生命周期问题还是 Ascend 运行问题。
