# v5：MoE 与 EP 并行（规划）

v0 → v4 已经把稠密模型的推理链路完整走通。v5 的主题是 **MoE（混合专家）接入** 与 **专家并行（EP）**，当前仅完成规划与文件树设计，代码尚未实现。

## 要解决的问题

MoE 模型（如 Qwen3-MoE 系列）在每个 Decoder 层用「路由器 + 多个 FFN 专家」替代单一 MLP：

```text
hidden_states [T, H]
      │
      ▼
   gate (Router) ──► top-k logits + 专家下标
      │
      ├──► expert_0 (FFN) ─┐
      ├──► expert_1 (FFN) ─┼──► 加权求和 ──► [T, H]
      └──► ...             ┘
```

相比稠密模型，需要额外解决：

1. **稀疏路由**：每个 token 只激活 Top-k 个专家，路由结果决定计算量；
2. **显存布局**：专家权重是三维张量 `[num_experts, 2 * intermediate, hidden]`，如何切分与加载；
3. **不均衡负载**：不同专家收到的 token 数不同，如何高效组织 grouped GEMM；
4. **专家并行**：专家分布到不同卡，token 需要经过 all-to-all 发往目标专家并收回结果。

## 规划的文件树

```text
vllm-v5/
├── run.py                      # 改写：+ --ep / --moe-backend / --eager / --no-compile
├── config.yaml                 # 改写：+ enable_ep / moe_backend
├── src/
│   ├── config.py               # 改写：+ enable_ep / moe_backend / is_moe
│   ├── moe/                    # 新增：稀疏专家
│   │   ├── block.py            # SparseMoeBlock: gate → route → experts
│   │   ├── experts.py          # 3D 权重、expert_map、HF 加载
│   │   ├── parallel.py         # MoEParallelConfig (TP / EP)
│   │   ├── fused.py            # fused_moe_forward 后端分发
│   │   └── kernels/
│   │       ├── triton.py       # grouped GEMM
│   │       ├── cuda.py         # JIT 加载 + workspace 池化
│   │       └── moe_kernels.cu  # align / mul_and_silu / moe_sum
│   ├── compute/
│   │   ├── worker.py           # 改写：resolve_moe_backend + MoEParallelConfig
│   │   ├── layers/
│   │   │   └── linear.py       # 改写：+ ReplicatedLinear（共享专家）
│   │   └── models/
│   │       ├── qwen3_moe.py    # 新增：Qwen3MoeForCausalLM
│   │       └── __init__.py     # 改写：注册 qwen3_moe
│   ├── distributed/
│   │   └── parallel_state.py   # 改写：EP 复用 TP 组
│   └── utils/
│       ├── profiler.py         # 性能剖析
│       ├── cuda_env.py         # CUDA 环境检测
│       └── paths.py            # 路径解析
├── tests/                      # 新增：MoE 单测 / GPU / 分布式
├── bench/                      # MoE 基准（moe_e2e / vs_vllm）
└── docs/                       # MoE 文档
```

## 核心知识点

### MoE 路由与融合计算

- **Top-k 路由**：`gate(hidden_states)` 得到 `[T, num_experts]` logits，取 top-k 后 softmax 得到权重；token 按专家分组。
- **从「token 找专家」到「专家找 token」**：与其让每个 token 分别调用专家，不如按专家聚合 token，对每个专家做一次连续 GEMM（grouped GEMM），减少 kernel 启动与访存碎片。
- **Grouped GEMM**：按每个专家收到的 token 数构造偏移表，一次 kernel 内处理所有专家的矩阵乘；Triton 实现与 CUDA 实现（`align / mul_and_silu / moe_sum`）互为对照。
- **共享专家 + 细粒度专家**：DeepSeek / Qwen 系列的常见结构，共享专家用 `ReplicatedLinear` 在每张卡复制计算。

### TP 与 EP 的差异

| 方面 | TP（张量并行） | EP（专家并行） |
| :--- | :--- | :--- |
| 切分对象 | 每个专家内部的权重矩阵 | 专家本身分散到不同 rank |
| 单 token 计算位置 | 每张卡都算同一 token 的切片 | token 被路由到持有目标专家的 rank |
| 通信原语 | all-reduce | all-to-all（dispatch + combine） |
| 负载特点 | 各卡计算量一致 | 取决于路由分布，需要负载均衡与容量因子 |

### 与 all-reduce 的区别

all-reduce 把每张卡的输入求和后广播给所有卡，所有卡拿到相同结果；all-to-all 是每张卡向其他卡分别发送不同数据并各自接收，适合 MoE 中 token 按路由结果分发。

## 落地计划

1. **正确性基线**：先在单卡实现 `SparseMoeBlock`（PyTorch 参考版），与 HuggingFace Qwen3-MoE 输出对齐；
2. **算子层**：实现 grouped GEMM 的 Triton 版本，对照 CUDA 版本与官方 vLLM 的性能；
3. **EP 并行**：在 `parallel_state` 中复用 TP 进程组建 EP 组，实现 dispatch / combine 的 all-to-all；
4. **性能验证**：与 v4 稠密版对比吞吐、延迟与显存占用，对照官方 vLLM 验证输出一致性；
5. **端到端测试**：补齐 V0 → V5 各项性能指标的统一 benchmark 脚本。

## 尚未覆盖的工作

教程也明确列出了距离生产级 vLLM 还缺少的部分：标准 OpenAI 接口、模型与硬件生态、权重/激活量化与 KV 量化、投机解码、完整前缀复用管理、多机多卡、系统化 bench/profiling 自动化、完整日志监控与错误追踪。
