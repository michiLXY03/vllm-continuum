# Continuum 论文 TTL 实现设计

## 1. 这次实现什么

当前分支已有完整的 KV pin 生命周期，但 TTL 仍是公开示例里的固定 2 秒。
这次把 TTL 决策替换成论文第 4.1、4.2 节的效用模型：

```text
工具历史 + 排队延迟 + workload memoryfulness + 重建耗时
                         ↓
              计算每个候选 TTL 的收益
                         ↓
                  选择收益最大的 TTL
```

KV Block 的 pin、到期释放、下一轮 handoff 和显存压力回退继续使用现有实现，
不修改 vLLM 的 Block Pool、Prefix Cache 或 NPU/GPU Worker。

## 2. 论文公式怎样落到代码里

论文公式 (1)：

$$
\tau^*=\arg\max_\tau
\left[
P(\tau,f)\times Benefit(r)-Cost(\tau,r)
\right]
$$

把共同的 $MemUsage(r)/M$ 消掉以后，论文给出实际实现使用的公式 (2)：

$$
\tau^*=\arg\max_\tau
\left[
P(\tau,f)\times
\left(T\times\eta+PrefillReload(r)\right)-\tau
\right]
$$

因此 TTL 模型真正需要四类输入：

| 输入 | 代码状态 | 更新时机 |
| --- | --- | --- |
| $S[f]$ | 每种工具的执行时间历史 | 同一 program 的下一请求到达时 |
| $T$ | 被提前释放后，返回请求经历的平均排队时间 | 该请求重新取得 KV Block 时 |
| $\eta$ | 已完成 program 的轮数相关性 | program 最后一步完成时 |
| $PrefillReload(r)$ | 根据上下文 token 数估算的 KV 重建时间 | 计算当前请求 TTL 时 |

`MemUsage(r)` 和平均显存占用 `M` 不需要进入最终 TTL 函数，因为它们在公式 (2)
中已经约掉。这不表示显存大小不重要，显存压力仍由 Scheduler 的 allocation failure
路径处理。

## 3. 原文函数与本次函数的对应

### 3.1 Algorithm 1

| 论文伪代码 | 本次代码 | 作用 |
| --- | --- | --- |
| `OnRequestArrive(r)` | `PaperTTLPolicy.on_request_arrival()` | 用本轮到达时间减去上轮完成时间，写入 $S[f]$ |
| `OnRequestFinish(r)` | `PaperTTLPolicy.on_request_finished()` | 解析工具、估算重建时间并计算 TTL |
| `CalcTTL(r, S[f])` | `PaperTTLPolicy._select_ttl()` | 枚举候选 TTL，最大化公式 (2) |
| `P[id] <- CalcTTL(...)` | `PinManager.pin()` | 保存 `request` 和绝对过期时间 |
| `current time > P[id]` | `PinManager.expire()` | 到期且没有后续请求等待时释放 |
| `CalcPriority(r, P)` | `ContinuumSchedulerMixin._continuum_rank()` | preempted、TTL、program FCFS 三段排序 |

### 3.2 论文 5.3 节的 Tool Call Handler

| 原文函数 | 本次函数 | 说明 |
| --- | --- | --- |
| `func_call_finish(tool, timestamp)` | `PaperTTLPolicy.on_request_finished()` | 保存 `(program_id, tool, finish_time)`，等待下一轮补齐耗时 |
| `update_tool_call_time(program_id, timestamp)` | `PaperTTLPolicy.on_request_arrival()` | 计算 `arrival - finish`，追加到全局和 per-tool 历史 |
| `set_up_ttl(request, tool)` | `PaperTTLPolicy._select_ttl()` | 选择 cold/global/tool 历史并计算最优 TTL |

### 3.3 论文公式中的辅助量

| 论文概念 | 本次类或函数 |
| --- | --- |
| 经验 CDF $P(\tau,f)$ | `ToolDurationHistory.finish_probability()` |
| 工具历史 $S[f]$ | `ToolDurationHistory` |
| 滑动窗口平均排队时间 $T$ | `SlidingWindowMean` |
| Memoryfulness $\eta$ | `MemoryfulnessEstimator` |
| `PrefillReload(r)` | `ReconstructionCostEstimator.estimate_seconds()` |
| 二次 profile 曲线 | `QuadraticReconstructionCostEstimator` |

## 4. TTL 怎样计算

### 4.1 候选值

论文不做连续优化，而是枚举历史里出现过的所有不同耗时，并额外加入 `0`：

```text
candidates = {0} union unique(S[f])
```

对每个候选值计算：

```text
benefit_seconds = T * eta + reconstruction_seconds
utility(tau) = finish_probability(tau) * benefit_seconds - tau
```

选择 utility 最大的候选值。相同 utility 时选择较短 TTL，避免无收益的额外占用。
如果最优候选是 `0`，本轮不 pin。

例子：

```text
S[f] = [1, 2, 4, 6, 12]
T * eta + PrefillReload = 10 秒

tau=1:  P=1/5, utility=1
tau=2:  P=2/5, utility=2
tau=4:  P=3/5, utility=2
```

`tau=2` 和 `tau=4` 收益相同，因此选择 2 秒。

### 4.2 三级冷启动

严格按论文的 `K=100` 切换：

```text
全局样本数 <= 100       -> cold-start TTL
全局样本数 > 100，
当前工具样本数 <= 100   -> 使用所有工具的全局历史
当前工具样本数 > 100    -> 使用当前工具自己的历史
```

论文说明 cold-start TTL 来自 `Exp(1)` 和 `eta=1`，但没有公开实验使用的
`Tdefault` 数值。公开代码固定为 2 秒。因此首版默认：

```text
cold_start_ttl_seconds = 2.0
```

这个值是兼容公开代码的工程回退，不冒充论文未公开参数。构造 `PaperTTLPolicy` 时
可以替换。

## 5. Prefill/Reload 重建耗时

论文要求针对每组硬件和模型离线采集：

```text
tokens = 1000, 2000, 4000, ... max_context_length
```

然后拟合：

$$
PrefillReload(tokens)=a\times tokens^2+b\times tokens+c
$$

首版提供两个实现：

```text
ConstantReconstructionCostEstimator
    没有 profile 时使用，默认 2 秒

QuadraticReconstructionCostEstimator
    输入离线拟合得到的 a、b、c，按论文曲线计算
```

论文没有给出具体模型和硬件的系数，因此不能把猜测系数写死。默认常量只保证算法
可以运行；生产复现实验时必须替换成目标硬件和模型的 profile。

## 6. 排队延迟 T 怎样在线更新

只统计论文所说的“KV 已被释放后重新返回”的请求：

```text
pin 到期 / 显存压力解除 pin / TTL 计算结果为 0
    -> 标记 program 已被释放

同一 program 的下一请求到达
    -> 记录 waiting_start

该请求成功取得 KV Block
    -> queue_delay = now - waiting_start
    -> 写入 SlidingWindowMean
```

窗口长度论文没有公开，首版默认 100，并允许构造时替换。冷启动时 `T=0`，与论文一致。

## 7. Memoryfulness eta 怎样在线更新

论文定义：

$$
\eta=-Corr(k,N-k)
$$

其中 `N` 是一个 program 的总请求数，`k` 是已经完成的请求数。首版在收到
`is_last_step=true` 后得到该 program 的 `N`，再把 `k=1..N` 的观测加入在线
Pearson 相关系数。

```text
没有足够的已完成 program -> eta = 1
相关系数可计算            -> eta = clamp(-corr, -1, 1)
```

默认 `eta=1` 与论文 cold-start 假设一致，不需要保存所有 program 明细，只保存相关
系数的累计量。

## 8. Scheduler 需要补齐的论文行为

### 8.1 优先级

论文顺序是：

```text
preempted request
    > TTL 内的 program
    > program-level FCFS
    > 同一 program 内 request FCFS
```

当前代码缺少第一段 `preempted` 排序，本次补齐。

### 8.2 TTL 到期但后续请求已到达

现有 `claim()` 已实现论文 5.2 节行为。后续请求一旦到达，pin 即使越过 TTL 也先不
释放；等新请求取得 KV Block 后再 `handoff()`。

### 8.3 显存压力回退

论文要求 allocation failure 时，从“program 到达最晚”的 pin 开始释放。当前代码按
是否 claimed 和到期时间选择，需要改成：

```text
program_arrival 越晚，越先释放
```

每释放一个 pin 就重试一次 allocation，能分配后立即停止，避免一次释放过多。

## 9. 状态和生命周期

```text
请求完成并识别到工具
    -> PaperTTLPolicy 计算 TTL
    -> TTL > 0: PinManager.pin
    -> TTL = 0: 标记 program 已释放

下一请求到达
    -> 记录工具真实耗时
    -> 若 pin 仍有效则 claim
    -> 若已释放则开始统计排队时间

下一请求取得 KV Block
    -> claim 场景执行 handoff
    -> evicted 场景更新 T

最后一步完成
    -> 更新 eta
    -> 清理 program 临时状态
```

## 10. 小步提交顺序

1. `【TTL实现】docs: add paper TTL model design`
2. `【TTL实现】feat: add TTL utility model`
3. `【TTL实现】feat: feed scheduler observations into TTL model`
4. `【TTL实现】fix: align scheduling fallbacks with paper`
5. `【TTL实现】test: cover paper TTL integration`

每一步都带独立测试，不把模型、Scheduler 接线和调度修正混在一个提交里。

## 11. 验收条件

- 全局样本不超过 100 时使用 2 秒 cold-start TTL；
- 全局样本足够但单工具样本不足时使用全局 CDF；
- 单工具样本超过 100 时使用 per-tool CDF；
- 候选 TTL 严格来自 `{0} + 历史唯一耗时`；
- `T`、`eta`、Prefill/Reload 都进入公式 (2)；
- 最后一步或无法识别工具时不 pin；
- preempted 优先级和 latest-program pressure victim 与论文一致；
- 普通 `fcfs/priority` Scheduler 行为不变；
- 同步和异步 Continuum Scheduler 使用同一 TTL 模型。
