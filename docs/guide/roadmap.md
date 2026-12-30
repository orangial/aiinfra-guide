# 学习路线

本站按「**先懂硬件与访存，再写算子，最后搭引擎**」的顺序组织内容。每个阶段都有可落地到本地项目的验收标准，而不是只看完文章就算完成。

## 阶段总览

| 阶段 | 主题 | 核心内容 | 入口 | 验收标准 |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 环境与工具链 | Windows 写代码、WSL 编译验证、云端 GPU 执行；`nvcc -c`、`cuobjdump`、`ncu` | [00 · 总览与环境](/cuda/00-overview) | 能独立完成编译、寄存器统计与 SASS 反汇编 |
| 1 | CUDA 编程基础 | 线程组织、执行模型、显存层次、同步与访存合并 | [01 · CUDA 编程基础](/cuda/01-cuda-basics) | 能手写 grid-stride loop 与元素级 kernel |
| 2 | CUDA 程序结构 | 错误检查、CUDA Event 计时、设备查询、kernel 骨架 | [02 · CUDA 程序结构](/cuda/02-program-structure) | 每个新 kernel 都有统一骨架与计时 |
| 3 | GPU 硬件与内存模型 | 合并访存、bank conflict、占用率、延迟隐藏、warp 分化 | [03 · GPU 硬件与内存模型](/cuda/03-hardware-memory) | 能解释每个优化对应的硬件瓶颈 |
| 4 | AIInfra 内核实战 | RMSNorm、Softmax、SGEMM 多级优化与 Triton 对照 | [04 · 实战 AIInfra 内核](/cuda/04-aiinfra-kernels)、[mini-cuda-ops](/cuda/mini-cuda-ops) | 正确性对拍通过 + 报告有效带宽 / TFLOPS |
| 5 | 推理引擎 v0 → v2 | 最小自回归、KV Cache / 分页显存、前缀缓存、Continuous Batching | [vLLM 从零实现](/inference/vllm/) | 能独立画出 v0~v2 数据流与 KV 生命周期 |
| 6 | 推理引擎 v3 | 输入管线、算子融合、paged Attention、CUDA Graph、torch.compile | [v3 · 单卡算子优化](/inference/vllm/v3) | 能说清每项优化的适用条件与负收益场景 |
| 7 | 推理引擎 v4 / v5 | TP / PP / DP、进程模型、进程组与集合通信；MoE 与 EP 规划 | [v4 · 单机多卡并行](/inference/vllm/v4)、[v5 规划](/inference/vllm/v5-plan) | 能推导权重如何切分、通信发生在哪一步 |
| 8 | 源码对照 | nano-vLLM 约 1200 行源码阅读，对照自研版差异 | [nano-vLLM 源码解读](/inference/nano-vllm) | 能映射调度、KV 管理、Attention 到自己的代码 |

## 三步环境工作流

本地学习不需要时刻占用 GPU，把「写代码」和「跑代码」拆开效率更高：

| 环境 | 用途 | 说明 |
| :--- | :--- | :--- |
| Windows / 本地编辑器 | 写代码、整理笔记、静态检查 | 纯 CPU 可完成 `python -m compileall`、AST 解析 |
| WSL + CUDA Toolkit | 编译验证、寄存器统计、SASS 反汇编 | 只需 core toolkit，不装驱动与完整 deb；`nvcc -c` 即可暴露大部分问题 |
| 云端 GPU（Kaggle T4×2 / 租用实例） | 数值正确性、性能实测、端到端接入 | 注意：CUDA 13 已不支持 sm_70 及以下；T4 用 `-arch=sm_75`，本地 5060 Ti 用 `sm_120`，Orin 用 `sm_87` |

::: tip 性能测试约定
所有算子计时使用 `cuda.Event`，先执行 20 次 warmup；有效带宽必须与当前实现的实际读写字节数一一对应，跨实现的对比表必须整表同卡重测。
:::

## 学习节奏建议

1. **一个阶段写两遍**：第一遍对照文档写，第二遍关掉参考默写，再改参数（tile 大小、block 大小）观察数字与寄存器变化。
2. **每个优化都留证据**：把编译日志、SASS 关键指令、benchmark 输出保存到项目 `docs/`，README 里只引用能复现的数据。
3. **用问题驱动阅读**：每个模块末尾列出的「要能回答」问题，就是面试时最容易被追问的点。
4. **如实记录负收益**：例如 CUDA Graph 在小 batch 下可能因捕获开销而变慢、端到端单算子收益受 Amdahl 定律限制，这些都写进文档，而不是只挑好看的数字。

## 面试自检清单

- 为什么融合 Add + RMSNorm 能加速？访存从多少字节降到多少字节？naive 版本为何「名义带宽」会超过峰值？
- Softmax 的 online 版本为什么在行内归约场景必要？它比 fused 版慢的开销来自哪里？
- SGEMM 的 shared tiling、register tiling、双缓冲各自解决什么瓶颈？算术强度如何估算？
- 为什么只有 KV 需要被缓存？分页显存的 FREE / USED / CACHED 三态与引用计数如何配合前缀缓存？
- Continuous Batching 相比静态分组收益来自哪里？chunked prefill 如何在不打断 decode 的前提下塞入长 prompt？
- CUDA Graph 捕获了什么？什么情况下应该关闭它？`torch.compile` 的首次编译成本如何权衡？
- TP 中列并行与行并行的权重切分维度和 all-reduce 位置？PP 阶段间传什么张量？DP 为什么推理副本之间不需要同步参数？

## 延伸阅读

- [学习日志（按日报时间线）](/logs/)：按日期顺序保留的 30 篇日报原文，适合复盘理解过程与踩坑
- [关于本站](/guide/about)：内容来源与本地项目目录映射
- [更新日志](/guide/changelog)：后续计划与已整理内容
