# 版本演进与文件树

`d:\code\cuda\` 下已建立 `vllm-v0` ~ `vllm-v4` 五个版本目录，对应教程的版本演进路线。当前 **`vllm-v0` ~ `vllm-v4` 均已完整实现**，每个版本目录独立可运行，详见各目录的 `README.md`（v0 为 Qwen3 单序列自回归生成 + 流式输出；v1 加 KV Cache / PagedAttention / 前缀缓存；v2 加 Continuous Batching；v3 加单卡算子优化；v4 加单机多卡 TP/PP/DP）。v5 为后续规划，按 ROADMAP.md 逐版推进。

> 教程版本线：v0 跑通最小推理 → v1 KV Cache + PagedAttention + 前缀缓存 → v2 Continuous Batching → v3 单卡算子优化 → v4 单机多卡并行 → v5 MoE / 专家并行。

## 版本演进

| 版本 | 主题 | src/ 行数 | Python 文件数 | 当前状态 |
| :--- | :--- | ---: | ---: | :--- |
| v0 | 跑通最小推理 | 738 | 12 | 已实现 |
| v1 | KV Cache + PagedAttention + 前缀缓存 | 1,887 | 26 | 已实现（见 `vllm-v1/README.md`） |
| v2 | Continuous Batching（并发调度） | 2,106 | 31 | 已实现（见 `vllm-v2/README.md`） |
| v3 | 单卡算子优化（CUDA Graph / compile / 算子融合 / Attention） | 3,508 | 36 | 已实现（见 `vllm-v3/README.md`） |
| v4 | 单机多卡并行（TP / PP / DP） | 5,888 | 47 | 已实现（见 `vllm-v4/README.md`） |
| v5 | MoE 与专家并行（EP） | 11,826 | 101 | 待实现 |

每版详细知识点与验收点见 ROADMAP.md，模块职责与数据流见 docs/ARCHITECTURE.md。

## 各版本项目文件树（v0 ~ v4）

> 说明：下面按教程的版本名书写（`vllm-v0` ~ `vllm-v5`）。`vllm-v0` ~ `vllm-v4` 五个目录已在 `d:\code\cuda\` 建好；v5 树作为后续规划先写入本文档，知识点见 ROADMAP.md。
>
> **关于重合**：v1~v4 是在上一版基础上**改写 / 新增 / 迁移**出来的，不是另写一套。同名文件在多个版本中出现属于正常演进；教程的 v1~v4 树主要展示**新增和改写的模块**，未列出的上一版文件默认沿用，或在重构时被迁移到新目录（详见下方「重合与迁移关系」）。

### v0：跑通最小推理

```text
vllm-v0/
├── run.py                      # CLI 入口
├── config.yaml                 # 默认推理参数
├── src/
│   ├── __init__.py
│   ├── config.py               # 模型配置
│   ├── model_hub.py            # 模型注册表
│   ├── engine.py               # 自回归循环
│   ├── model.py                # Qwen3 模型（Embedding → Decoder × N → LM Head）
│   ├── model_loader.py         # safetensors 权重装载
│   ├── sampler.py              # 采样策略
│   └── layers/
│       ├── __init__.py
│       ├── attention.py        # GQA + 因果 SDPA
│       ├── activation.py       # SiluAndMul
│       ├── layernorm.py        # RMSNorm
│       └── rotary.py           # RoPE 位置编码
└── docs/
    └── ARCHITECTURE.md         # v0 设计文档
```

### v1：KV Cache + PagedAttention + 前缀缓存（已实现）

```text
vllm-v1/
├── run.py                      # 改写：CLI 入口（+ --prefix-backend / --block-size）
├── src/
│   ├── config.py               # 改写：+ block_size / prefix_backend / num_kv_blocks
│   ├── model.py                # 改写：Attention 增加 layer_id
│   ├── engine.py               # 改写：prefill / decode 双路径，驱动 KVManager
│   ├── kv/                     # 新增：KV 生命周期与分页
│   │   ├── pool.py             # 物理 block 池（free / used / cached 三态）
│   │   ├── sequence.py         # 请求逻辑状态 + 页表
│   │   ├── manager.py          # 订页 / 补页 / 还页
│   │   ├── context.py          # ForwardContext 访存契约
│   │   └── prefix/             # 前缀索引
│   │       ├── hash_index.py   # 链式哈希字典
│   │       ├── hash_util.py    # 块哈希计算
│   │       ├── radix_index.py  # radix 索引（match / publish / pin / release）
│   │       ├── radix_tree.py   # 压缩前缀树
│   │       └── noop.py         # 空实现
│   ├── pagedattention/         # 新增：页式读写
│   │   ├── slots.py            # 逻辑位置 → 物理 slot
│   │   └── store.py            # write 散射 / gather 聚合
│   └── layers/
│       └── attention.py        # 改写：PagedStore.write → gather → SDPA
└── docs/
```

### v2：Continuous Batching（并发调度）（已实现）

```text
vllm-v2/
├── run.py                      # 改写：+ --batch
├── config.yaml                 # 改写：+ max_num_seqs / max_num_batched_tokens / mix_prefill_decode
├── src/
│   ├── config.py               # 改写：+ max_num_seqs / max_num_batched_tokens
│   ├── sampling_params.py      # 新增：每请求采样参数 dataclass
│   ├── engine/                 # 新增：Engine 拆包（v1 是单文件 src/engine.py）
│   │   ├── scheduler.py        # 新增：waiting / running、chunked prefill、PD 混跑
│   │   ├── model_runner.py     # 新增：组 batch、绑 context、跑模型、采样
│   │   └── engine.py           # 改写：step = schedule → run → postprocess, generate_batch
│   ├── kv/
│   │   ├── sequence.py         # 改写：多请求 Sequence 生命周期
│   │   ├── manager.py          # 改写：多请求 admission（can_allocate / can_append / may_append）
│   │   └── gather.py           # 新增：_write_kv / _gather_kv
│   ├── pagedattention/
│   │   └── store.py            # 改写：write 支持 decode batch 展平
│   └── layers/
│       └── attention.py        # 改写：prefill chunk + decode 合批
└── docs/
```

### v3：单卡算子优化（已实现）

```text
vllm-v3/
├── run.py                      # 改写：+ --cg / --compile / --batch
├── config.yaml                 # 改写：+ kvcache_block_size / gpu_memory_utilization / torch_compile / enforce_eager
├── src/
│   ├── config.py               # 改写：kvcache_block_size=256 / enforce_eager 等
│   ├── control/                # 新增：控制面（v2 的 engine/ 拆出）
│   │   ├── engine.py           # 改写：step = schedule → run → postprocess
│   │   └── scheduler.py        # 改写：waiting / running、chunked prefill
│   ├── data/                   # 新增：数据面（v2 的 kv/ + 批数据拆出）
│   │   ├── batch.py            # 新增：常驻 GPU buffer + pin_memory H2D
│   │   ├── block_manager.py    # 新增：多请求 block 分配
│   │   ├── kv_ops.py           # 新增：Triton scatter 写核
│   │   └── manager.py          # 改写：KV 布局 [2,L,blocks,bs,n_kv,hd]
│   ├── compute/                # 新增：计算面（v2 的 layers/ + 推理编排拆出）
│   │   ├── cuda_graph.py       # 新增：Decode CUDA Graph
│   │   ├── executor.py         # 新增：执行入口
│   │   ├── model_runner.py     # 改写：decode/prefill 编排 + compile + CG fast path
│   │   ├── sampler.py          # 新增：批量采样
│   │   ├── layers/
│   │   │   ├── attention.py    # 改写：FlashAttention paged
│   │   │   └── ops.py          # 新增：FlashInfer RoPE/SiLU custom op
│   │   └── models/
│   │       ├── qwen3.py        # 改写：QKV / Gate-Up GEMM 融合
│   │       └── loader.py       # 新增：快速权重加载
├── bench/                      # 性能基准
├── test/                       # 测试
└── docs/                       # 设计文档
```

### v4：单机多卡并行（TP / PP / DP）（已实现）

```text
vllm-v4/
├── run.py                      # 改写：+ --tp / --pp / --dp / --pp-layer-counts / --device-ids
├── run_torchrun.py             # 新增：多机 torchrun 入口
├── config.yaml                 # 改写：+ tp_size / pp_size / dp_size / nccl 等
├── src/
│   ├── config.py               # 改写：tp/pp/dp/pp_layer_counts/device_ids/nccl_port
│   ├── control/
│   │   ├── client.py           # 新增：Client 屏蔽调用差异
│   │   ├── core.py             # 新增：EngineCore
│   │   ├── executor.py         # 新增：Executor
│   │   └── mp_client.py        # 新增：多进程 Client
│   ├── data/
│   │   └── kv.py               # 改写：driver 侧 KV 账本（原 manager.py）
│   ├── compute/
│   │   ├── batch.py            # 新增：GPU 侧 batch（v3 只有 data/batch.py）
│   │   ├── kv_ops.py           # 改写：原 data/kv_ops.py 移入
│   │   ├── kv_pool.py          # 新增：GPU 上的 KV 张量池
│   │   ├── model_runner.py     # 改写：按 rank 组织前向
│   │   ├── worker.py           # 新增：每卡 Worker
│   │   ├── layers/
│   │   │   ├── linear.py       # 新增：列并行 / 行并行 Linear
│   │   │   ├── vocab_parallel.py # 新增：词表并行
│   │   │   └── attention.py    # 改写：TP 切 head
│   │   └── models/
│   │       └── qwen3.py        # 改写：接入并行层
│   └── distributed/            # 新增：并行通信
│       ├── parallel_state.py   # rank / 进程组管理
│       ├── communication_op.py # all-reduce / all-gather 封装
│       ├── control_channel.py  # 控制通道
│       └── utils.py            # 通信辅助
├── test/                       # 并行正确性测试
├── bench/                      # 吞吐基准
└── docs/                       # 设计文档
```

## 重合与迁移关系

这不是重复代码：每个版本目录只保留**该版本**的代码，后续升级是在上一版基础上重构；「重合」分四种情况：

| 情况 | 例子 | 是否重复实现 |
| :--- | :--- | :--- |
| 同名沿用（树里未列） | v0 的 `config.yaml`、`model_hub.py`、`model_loader.py`、`sampler.py`、`layers/{activation,layernorm,rotary}.py` 在 v1 中仍沿用，教程树只画新增/改写部分 | 否，直接继承 |
| 同名改写 | `run.py`、`src/config.py`、`src/model.py`、`src/layers/attention.py`、`src/engine.py` 在 v1/v2/v3/v4 反复出现，但内容逐版升级（如 `Attention` 在 v1 加 `layer_id`） | 否，版本替换 |
| 路径拆分 / 迁移 | `src/engine.py` → v2 `src/engine/{engine,scheduler,model_runner}.py` → v3 `src/control/{engine,scheduler}.py`；`src/kv/manager.py` → v3 `src/data/manager.py` → v4 `src/data/kv.py`；v3 `src/data/kv_ops.py` → v4 `src/compute/kv_ops.py`；v0–v2 的 `layers/`、`models/` → v3 `src/compute/{layers,models}/` | 否，旧路径被替换 |
| 真正新增 | v1 `src/kv/*`、`src/pagedattention/*`；v2 `src/engine/*`、`src/sampling_params.py`、`src/kv/gather.py`；v3 `control/`、`data/`、`compute/`、`cuda_graph.py`；v4 `src/control/{client,core,executor,mp_client}.py`、`src/compute/{worker,kv_pool}.py`、`src/distributed/*`、`run_torchrun.py` | 是新增模块 |

**记忆方式**：v0 单文件直筒式 → v1 加 `kv/` + `pagedattention/` → v2 把 `engine.py` 拆成 `engine/`（调度/执行分离）→ v3 按「控制面 control / 数据面 data / 计算面 compute」三面拆分 → v4 在三面之外加 `distributed/` 并把每卡进程化。



## 版本入口

| 版本 | 文档 | 一句话 |
| :--- | :--- | :--- |
| v0 | [跑通最小推理](/inference/vllm/v0) | 无 KV Cache，每步重算全前缀 |
| v1 | [KV Cache 与分页显存](/inference/vllm/v1) | 三态块池 + 页表 + 前缀缓存 |
| v2 | [Continuous Batching](/inference/vllm/v2) | waiting/running、chunked prefill、PD 混跑 |
| v3 | [单卡算子优化](/inference/vllm/v3) | 控制/数据/计算三面、CUDA Graph、算子融合 |
| v4 | [单机多卡并行](/inference/vllm/v4) | TP / PP / DP、Worker 进程与通信面 |
| v5 | [MoE 与 EP 规划](/inference/vllm/v5-plan) | 稀疏专家、grouped GEMM、专家并行 |
