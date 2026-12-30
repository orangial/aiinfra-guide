# TP / PP / DP 三类并行

大模型推理的并行策略围绕「把什么切到多张卡上」划分。理解每种并行切什么、权重怎么加载、通信发生在哪里，是读懂 v4 代码的前提。

## 总览对比

| 并行 | 切分对象 | 权重加载方式 | 通信原语 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| TP 张量并行 | 单层内的权重矩阵（attention head、MLP intermediate、词表） | 列并行切输出维、行并行切输入维、词表切 vocab 维 | 行并行后 all-reduce；embedding all-reduce；LM Head all-gather | 单机内、高速互联；降低单层计算延迟 |
| PP 流水线并行 | 按 Decoder 层切成多个 stage | 每个 stage 只加载自己负责的层；embedding 只在 stage 0，norm/lm_head 只在最后 stage | stage 间 send/recv 隐藏状态 | 模型层数多、需要跨卡装下权重 |
| DP 数据并行 | 不同请求分配给不同完整副本 | 每个副本加载完整模型（自身可按 TP/PP 切分） | 推理无需同步参数 | 提升吞吐、隔离请求 |
| EP 专家并行（v5） | MoE 的专家分散到不同卡 | 每个 rank 只加载本地专家；共享专家复制 | all-to-all | MoE 模型 |

## 张量并行（TP）

### 列并行与行并行

以 MLP 为例：

```text
x [T, H]
  ├─► gate_proj (列并行，按 intermediate 切分) ─┐
  ├─► up_proj   (列并行，按 intermediate 切分) ─┴─► SiluAndMul
  │
  └─► down_proj (行并行，按 intermediate 切分，输出后 all-reduce)
```

- **ColumnParallelLinear**：权重按输出维切分，每个 rank 拿到一部分输出列；如果 `gather_output=True` 则最后 all-gather 回完整输出，通常在 MLP 内部保持 `gather_output=False`，直接喂给行并行层。
- **RowParallelLinear**：权重按输入维切分，每个 rank 计算部分和，前向结束后 `all_reduce` 得到完整结果。
- **VocabParallelEmbedding**：词表按 rank 切分；token 落在本地词表范围时查表，否则输出零向量，最后跨 rank all-reduce。
- **ParallelLMHead**：LM Head 权重按词表切分，得到本地 logits 后 all-gather 或做分布式 argmax / 本地采样后汇总。

### Attention 的 head 切分

- 每个 rank 持有 `num_heads_local = num_heads // tp_size` 个 Q head；
- Qwen3 使用 GQA，要求 `num_key_value_heads % tp_size == 0`（或复制 KV head），不满足时在配置校验阶段显式报错；
- Q/K/V 投影是列并行（按 head 维切分），O 投影是行并行（按 head 维切分输入后 all-reduce）；
- QK-Norm 与 RoPE 都在本地 head 上计算，不影响数值一致性（RoPE 位置相同）。

### 权重加载切片

| 层 | 权重名示例 | 切分维度 |
| :--- | :--- | :--- |
| q/k/v_proj | `model.layers.i.self_attn.q_proj.weight` | dim 0（输出维按 head 切） |
| o_proj | `model.layers.i.self_attn.o_proj.weight` | dim 1（输入维按 head 切） |
| gate/up_proj | `model.layers.i.mlp.gate_proj.weight` | dim 0（intermediate 切） |
| down_proj | `model.layers.i.mlp.down_proj.weight` | dim 1（intermediate 切） |
| embed_tokens | `model.embed_tokens.weight` | dim 0（词表切，非整除时补零） |
| lm_head | `lm_head.weight` | dim 0（词表切；tie 时复用 embedding） |

## 流水线并行（PP）

- `pp_layer_counts` 指定每个 stage 的层数（默认均分 `num_hidden_layers`），每 stage 至少 1 层；
- stage 0 持有 embedding，最后 stage 持有最终 RMSNorm 与 LM Head；
- 前向时每个 stage 计算完本段层后，把隐藏状态 `[T, hidden]` 通过 `send/recv` 发给下一个 stage；
- 生成 logits 与采样只在最后 stage 做；
- 流水线并行的代价是「气泡」：如果不同时运行多个 micro-batch，后续 stage 会有空闲时间（实现中可先串行跑通，再调度多 micro-batch 重叠）。

## 数据并行（DP）

- `world = dp_size × pp_size × tp_size`；rank 映射通常是 `tp_rank` 最快、`pp_rank` 次之、`dp_rank` 最慢；
- 每个 DP 副本是一个独立完整模型 + 独立调度器 + 独立 KV 账本；
- 推理阶段副本之间不需要同步参数（没有反向传播），只需把请求分给不同副本即可；
- 关注点从「通信」转向「负载均衡」：长短请求混合时可能需要跨副本调度。

## 进程组与 rank 映射

`parallel_state.py` 负责建立进程组：

```text
world_size = dp_size * pp_size * tp_size

rank = dp_rank * (pp_size * tp_size) + pp_rank * tp_size + tp_rank

- TP group：同一 (dp, pp)，固定 tp_rank 变化
- PP group：同一 (dp, tp)，固定 pp_rank 变化
- DP group：同一 (pp, tp)，固定 dp_rank 变化
```

常用集合通信封装：

| 原语 | 用途 |
| :--- | :--- |
| `all_reduce` | 行并行输出求和；embedding 输出求和 |
| `all_gather` | 词表并行 LM Head 汇总完整 logits |
| `reduce_scatter` | 某些并行方案中替代 all-reduce + slice |
| `send` / `recv` | PP 阶段间传递隐藏状态 |
| `broadcast` | 广播采样结果 / 控制命令 |

## 在 v4 代码中的位置

| 并行概念 | 代码位置 |
| :--- | :--- |
| 列并行 / 行并行 Linear | `src/compute/layers/linear.py` |
| 词表并行 Embedding 与 LM Head | `src/compute/layers/vocab_parallel.py` |
| TP 切 head 的 paged Attention | `src/compute/layers/attention.py` |
| 并行 Qwen3 模型与 PP 切层 | `src/compute/models/qwen3.py` |
| 按 rank 切分权重加载 | `src/compute/models/loader.py` |
| 进程组与 rank 管理 | `src/distributed/parallel_state.py` |
| 集合通信封装 | `src/distributed/communication_op.py` |
| 每卡 Worker 进程与控制通道 | `src/compute/worker.py`、`src/distributed/control_channel.py` |
| 多进程 / torchrun 启动 | `run.py`、`run_torchrun.py` |

完整代码讲解见 [v4 · 单机多卡并行](/inference/vllm/v4)。
