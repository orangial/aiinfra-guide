# nano-vLLM 源码解读

nano-vLLM 是一个约 1200 行 Python 的轻量 vLLM 实现，用少量代码覆盖了生产级引擎的核心机制：前缀缓存、Continuous Batching、CUDA Graph、FlashAttention 与 Tensor Parallelism。把自研的 vLLM v0~v4 与它对照阅读，可以快速检查哪些工程细节容易被省略。

本地源码位于 `D:\code\cuda\projetct2\`，核心代码约 1200 行（`nanovllm/`）。

## 目录与分层

```text
nanovllm/
├── llm.py                  # 对外入口 LLM（继承 LLMEngine）
├── config.py               # 运行配置（块大小、并发、TP 等）
├── sampling_params.py      # 采样参数
├── engine/
│   ├── llm_engine.py       # 引擎主循环：add_request → step 循环
│   ├── scheduler.py        # waiting / running 调度 + chunked prefill
│   ├── block_manager.py    # 块池 + 前缀缓存哈希表
│   ├── sequence.py         # 请求状态
│   └── model_runner.py     # 组 batch、前向、CUDA Graph、TP 多进程
├── models/
│   └── qwen3.py            # Qwen3 模型 + 并行层集成
├── layers/
│   ├── attention.py        # Triton store_kvcache kernel + FlashAttention
│   ├── linear.py           # 列并行 / 行并行 / 词表并行
│   ├── embed_head.py       # 词表并行 Embedding / LM Head
│   ├── rotary_embedding.py # RoPE（含 cos/sin cache）
│   ├── layernorm.py / activation.py / sampler.py
└── utils/
    ├── context.py          # ForwardContext（contextvars 风格）
    └── loader.py           # 权重加载
```

## 关键机制对照

### 1. 引擎主循环（`engine/llm_engine.py`）

- `add_request(prompt, sampling_params)` 编码 prompt 并构造 `Sequence` 入队；
- `step()` 每次调用 `scheduler.schedule()` 得到 `(seqs, is_prefill)`，交给 `model_runner.run` 执行前向并回填输出 token；
- 支持多步循环直到所有请求结束；与自研 v2 的 `step = schedule → run → postprocess` 完全同构。

### 2. 调度器（`engine/scheduler.py`）

- `waiting` / `running` 两个 deque；
- 先尝试调度 waiting 中的 prefill（受 `max_num_seqs` 与 `max_num_batched_tokens` 约束），通过 `block_manager.can_allocate` 做前缀匹配与容量检查；
- 仅对第一个请求允许 chunked prefill（注释写着 `only allow chunked prefill for the first seq`），是一个值得注意的简化；
- 再为 running 请求各安排 1 个 decode token。

对照自研 v2：自研版把「chunked prefill 预算切分 + KV 准入 + PD 混跑/分离」拆成了更显式的 `ScheduledSequence` 结构，nano-vLLM 则更紧凑。

### 3. 块管理与前缀缓存（`engine/block_manager.py`）

- 每个 `Block` 记录 `block_id / ref_count / hash / token_ids`；
- `compute_hash(token_ids, prefix)` 用 `xxhash.xxh64` 做链式哈希（`prefix` 即前一块哈希），用于前缀匹配；
- `free_block_ids` 与 `used_block_ids` 两个集合维护空闲/在用块；
- 请求结束或分配新块时按引用计数回收，哈希命中的块可跨请求复用。

对照自研 v1：自研版把块池单独拆成 `KVCachePool`（FREE / USED / CACHED 三态 + 引用计数），前缀索引又分 hash / radix / noop 三种后端，结构更教学化。

### 4. KV 写入与 Attention（`layers/attention.py`）

- `store_kvcache_kernel` 是 Triton kernel：按 `slot_mapping` 把本步 K/V 散射写入 `k_cache` / `v_cache`，越界 slot（`-1`）直接跳过；
- 前向时 prefill 调 `flash_attn_varlen_func`，decode 调 `flash_attn_with_kvcache`，由 FlashAttention 直接读分页 KV 缓存；
- `Attention` 读取 `get_context()` 中的 `slot_mapping` / `cu_seqlens` / `block_tables` 等。

对照自研 v3：自研版用 `kv_ops.reshape_and_cache` 复刻了同样的 Triton 写核并提供 PyTorch 回退；Attention 在无 FlashAttention 环境下降级为 `PagedStore.gather + SDPA`。

### 5. 模型执行与 CUDA Graph（`engine/model_runner.py`）

- 初始化时 `dist.init_process_group("nccl", ...)`，`torch.cuda.set_device(rank)`，按 rank 构建模型并加载权重；
- `warmup_model()` 先跑一次最大长度前向再 `allocate_kv_cache()` 按剩余显存估算块数；
- 非 `enforce_eager` 时 `capture_cudagraph()`：按 batch size 分桶捕获 decode 前向，回放时只更新输入 buffer；
- TP 时 rank 0 通过 `SharedMemory` 广播采样结果给其他 rank，再用 `Event` 同步。

对照自研 v3/v4：自研版把 CUDA Graph 封装为 `compute/cuda_graph.py`，TP/PP/DP 多进程与进程组管理放在 `distributed/` 与 `control/`，结构更分层。

### 6. 并行层（`layers/linear.py` / `embed_head.py`）

- `ColumnParallelLinear` / `RowParallelLinear` / `VocabParallelEmbedding` / `ParallelLMHead` 与自研 v4 的接口几乎一一对应；
- 行并行输出后 `all_reduce`，词表并行输出后 `all_gather` 或本地 argmax 汇总。

## 阅读建议

1. 先读 `engine/llm_engine.py` 掌握引擎生命周期；
2. 再读 `engine/scheduler.py` 与 `block_manager.py`，对照自研 v1/v2 看调度与块管理的等价实现；
3. 读 `layers/attention.py` 的 Triton kernel，对照自研 v3 的 `kv_ops.py`；
4. 最后读 `models/qwen3.py` 与 `layers/linear.py`，对照自研 v4 的并行模型。

## 性能参考（来自项目 README）

| 推理引擎 | 输出 tokens | 耗时 (s) | 吞吐 (tokens/s) |
| :--- | ---: | ---: | ---: |
| vLLM | 133,966 | 98.37 | 1361.84 |
| Nano-vLLM | 133,966 | 93.41 | 1434.13 |

测试环境：RTX 4070 Laptop 8GB，Qwen3-0.6B，256 条请求，输入/输出长度随机 100~1024 tokens。该数据仅作参考，换卡后需要重测。
