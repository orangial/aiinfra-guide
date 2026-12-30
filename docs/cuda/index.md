# CUDA 编程与算子优化

GPU 编程是 AI Infra 的地基：先理解线程如何映射到硬件、访存为什么是主要瓶颈，再动手写算子并用量化数据验证优化。

## 章节导航

| 章节 | 内容 | 适合谁 |
| :--- | :--- | :--- |
| [00 · 总览与 Kaggle 环境](/cuda/00-overview) | 6 周题目驱动学习计划、云端 GPU 环境与编译参数 | 刚开始接触 CUDA |
| [01 · CUDA 编程基础](/cuda/01-cuda-basics) | 核函数、线程编号、编译与架构兼容性 | 第一次写 kernel |
| [02 · CUDA 程序结构](/cuda/02-program-structure) | 错误检查、计时、设备查询、工程骨架 | 想让代码工程化 |
| [03 · GPU 硬件与内存模型](/cuda/03-hardware-memory) | 合并访存、bank conflict、占用率、延迟隐藏、warp 分化 | 想解释「为什么快」 |
| [04 · 实战 AIInfra 内核](/cuda/04-aiinfra-kernels) | RMSNorm / Softmax / SGEMM 综合实战 | 准备面试手撕 |
| [mini-cuda-ops](/cuda/mini-cuda-ops) | 三类算子的多级实现、Triton 对照与实测数据 | 想看完整工程与 benchmark |
| [CUDA Kernel Samples 路线](/cuda/kernel-samples) | 高频算子题单：reduce / transpose / gemv / sgemm | 系统刷 CUDA 题 |

## 这个模块的核心结论

- **GPU 程序 90% 的时间在等内存**：优化的第一步永远是算清楚每个元素读写多少字节，再看有效带宽离硬件峰值多远。
- **融合的收益来自访存下降**：例如 Add+RMSNorm 从 3 个 kernel 的 28 B/元素降到 fused 的 12 B/元素，耗时下降幅度与访存量下降幅度基本对应。
- **向量化与访存合并决定带宽利用率**：`float4` 让 SASS 生成 `LDG.E.128` / `STG.E.128`；不做向量化的融合版往往追不平 PyTorch。
- **口径要诚实**：同一个表里的数据必须来自同一张卡；名义有效带宽若超过峰值，要说明其中哪些字节命中了 L2。

## 性能测试统一约定

```text
1. 正确性：与 PyTorch / Triton 参考实现对拍，覆盖非对齐与边界形状
2. 计时：cuda.Event + 至少 20 次 warmup + 多次迭代取中位数
3. 指标：有效带宽 = 实际读写字节数 / 耗时；算力 = 浮点运算量 / 耗时
4. 归因：寄存器数、smem、SASS 指令、ncu 指标与理论估算互相印证
```
