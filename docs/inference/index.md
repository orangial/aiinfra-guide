# 推理引擎

这个模块记录「从零实现一个 vLLM」的完整演进过程。五个版本彼此独立、均可单独运行，每一版只比上一版多解决一类问题。

## 版本演进

| 版本 | 主题 | 关键变化 | 文档 |
| :--- | :--- | :--- | :--- |
| v0 | 跑通最小推理 | Qwen3 模型结构、safetensors 加载、自回归循环、流式输出、采样 | [v0](/inference/vllm/v0) |
| v1 | KV Cache + 分页显存 + 前缀缓存 | `ForwardContext` 契约、三态块池、链式哈希 / Radix 前缀索引 | [v1](/inference/vllm/v1) |
| v2 | Continuous Batching | waiting/running 双队列、chunked prefill、PD 混跑、每请求采样参数 | [v2](/inference/vllm/v2) |
| v3 | 单卡算子优化 | 控制/数据/计算三面拆分、CUDA Graph、torch.compile、算子融合、Triton KV 写核 | [v3](/inference/vllm/v3) |
| v4 | 单机多卡并行 | TP / PP / DP、每卡 Worker 进程、进程组与集合通信、控制通道 | [v4](/inference/vllm/v4) |
| v5 | MoE 与 EP（规划） | 稀疏专家、grouped GEMM、专家并行 | [v5 规划](/inference/vllm/v5-plan) |

## 阅读顺序建议

1. 先看 [版本演进与文件树](/inference/vllm/)，理解「同名沿用 / 同名改写 / 路径迁移 / 真正新增」四种关系；
2. 按 v0 → v4 顺序读每个版本的架构与关键代码；
3. 读完自研版后，用 [nano-vLLM 源码解读](/inference/nano-vllm) 对照一个约 1200 行的成熟轻量实现，检查自己漏掉了哪些工程细节；
4. 最后看 [分布式并行模块](/distributed/)，把 v4 的进程模型与通信原语单独吃透。

## 一条主线

```text
prompt tokens
   │
   ▼
Scheduler（v2+）：waiting / running、预算、chunked prefill、KV 准入
   │  每个 step 产出：参与请求 + 每个请求的新 token 切片
   ▼
ModelRunner / Executor：组 batch → ForwardContext → 模型前向 → 采样
   │
   ▼
KVManager / KVBlockLedger：分页块池 + 页表 + 前缀缓存 + 引用计数
   │
   ▼
Attention：写新 KV（scatter）→ 聚合上下文（gather）→ 掩码注意力
```

从 v0 到 v4，模型结构基本不变，变化几乎都发生在这条主线的**调度、显存管理、执行效率与并行方式**上。
