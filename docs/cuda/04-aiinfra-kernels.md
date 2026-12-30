# 实战 · AI Infra 内核（题5.1–5.5，选做）

> 前置：完成第 2/3/4 章。本阶段把前面所有招式组合起来，写真正出现在 LLM 推理引擎里的 kernel。
> 每道题都要求：对拍 PyTorch（正确性）+ 报告 GB/s 或 TFLOPS（性能）+ 与原生实现对比。

---

## 题5.1 fused Softmax

**文件** `infra/p51_softmax.cu`

**知识点**：行级并行、数值稳定、fused kernel（中间值不落地显存）。

**题目**：(4096, 40960) 矩阵按行 softmax——列数对应 LLM 词表维度。一行一个 block。

**先写数学**：

```
m = max(x)                 // pass1：行最大值，防止 exp 上溢
e = exp(x - m)             // pass2：同时累加 sum
y = e / sum                // pass3：归一化
```

**模板**：

```cpp
/// @brief 行 softmax：一个 block 负责一行
/// @param cols 每行元素数（可能 > blockDim.x，需要循环）
__global__ void softmaxRows(const float* in, float* out, int cols) {
  int row = blockIdx.x;
  const float* x = in + (size_t)row * cols;
  float* y = out + (size_t)row * cols;

  // pass1: 行最大值 —— shared 归约（复用题4.10 的 v2 模式）
  // TODO: 每线程在自己负责的分段求局部 max → shared → 归约

  // pass2: y[i] = expf(x[i] - max)，同时累加局部 sum → 归约
  // TODO

  // pass3: y[i] /= sum
  // TODO
}
```

**对拍**（Python cell）：

```python
import torch
x = torch.randn(4096, 40960, device='cuda')
ref = torch.softmax(x, -1)
# 把 kernel 结果读回后：
print("allclose:", torch.allclose(my, ref, atol=1e-5))
```

**带宽核算**：每元素读 4B + 写 4B，理论流量 = `2 × rows × cols × 4B`。**理论带宽占比就是本题评分**。

**验收**：
- allclose(1e-5)
- 报告耗时与 GB/s
- 能解释为什么必须减 max（不加会得到 inf 或 nan）

**面试考点**：fused kernel 的意义 = 中间结果不出显存。这是 "PyTorch 的 softmax 为什么快" 的底层答案。

---

## 题5.2 GEMM 优化阶梯

**文件** `infra/p52_gemm.cu`

**题目**：4096³ sgemm，四个台阶，每级测 TFLOPS 并与 `torch.matmul`（cuBLAS）对比。

| 版本 | 策略 | 预期 TFLOPS |
|---|---|---|
| v0 | naive：1 线程 1 输出 | 0.5–1 |
| v1 | shared tile 32×32（题4.5 A 的产物） | 3–4 |
| v2 | +寄存器分块：每线程算 4×4 输出 | 5–6 |
| v3 | +双缓冲 / 更多 ILP（选做） | 冲 6–7 |
| 参照 | cuBLAS | ~6–7 |

**v2 要点**：
- block 负责 64×64 的 C 子块（16×16 线程）
- 每线程 4×4 = 16 个寄存器 accumulator
- A/B 仍经 shared 中转，但每次 shared 读喂出 4 个 FMA

**TFLOPS 换算**：

```cpp
double tflops = 2.0 * n * n * n / (ms * 1e-3) / 1e12;
```

**剖析**：

```bash
!nsys profile -o gemm --force-overwrite true ./p52 && nsys stats gemm.nsys-rep
```

看三个指标：SM Busy、DRAM Throughput、实际 TFLOPS。

**验收**：
- v2 ≥ 5 TFLOPS（约为 cuBLAS 的 75%）；v3 目标 ≥ 6 TFLOPS（≈ cuBLAS 的 90%）
- 画出 v0→v3 的 TFLOPS 阶梯图
- 每个台阶能用一句话说清"为什么快"

**面试考点（本课程最硬的故事）**：
- roofline：T4 算术强度拐点 ≈ 8.1 TFLOPS ÷ 320 GB/s ≈ **25 FLOP/Byte**。naive 版在拐点下方（带宽受限），优化后推到拐点上方（算力受限）
- 一句话版本：「我手写 GEMM 从 ~0.8 优化到 ~5.5 TFLOPS，台阶是 shared 分块 + 寄存器分块 + ILP，最后达到 cuBLAS 的 ~80%」

---

## 题5.3 fused LayerNorm

**文件** `infra/p53_layernorm.cu`

**题目**：(8192, 4096) 行归一化：`y = (x - μ) / sqrt(σ² + ε) * γ + β`。一行一个 block（结构复用题5.1）。

**要求**：
- 均值、方差两 pass（分段累加 + shared 归约）
- **进阶**：Welford 单 pass 算法（免两次扫数据）
- 与 `torch.nn.functional.layer_norm` 对拍

**验收**：
- allclose(1e-4)
- 对比题5.1：softmax 是 3 pass，LayerNorm 最少几 pass？差在哪？
- 报告 GB/s 与理论占比

**面试考点**：
- 数值稳定深坑：`E[x²] − E[x]²` 在大数相减时误差爆炸，Welford 才稳
- fused add + layernorm 是 vLLM/SGLang 的真实优化点

---

## 题5.4 FlashAttention 简化版（进阶）

**文件** `infra/p54_flash_attn.cu`

**题目**：单头、d=64、seq ≤ 2048 的 causal attention：

```
S = Q·Kᵀ / √d      （N×N）
P = softmax(S)     按行
O = P·V            （N×d）
```

标准做法要把 N×N 的 S、P 写进显存再读回。你的 kernel：**K/V 分块装载，用在线 softmax，N×N 矩阵全程不落地**。

**算法（先把数学写对再动手）**：

对每个 Q 行 i，维护 running max `m`、running sum `l`、输出累加 `O`：

```
对每个 K 块 [k0, k1):
  s_j = q · k_j / √d          (j ∈ [k0, k1))
  m_new = max(m, max(s_j))
  l_new = l * exp(m - m_new) + Σ exp(s_j - m_new)
  O_new = O * exp(m - m_new) + Σ exp(s_j - m_new) * v_j
  m, l, O ← m_new, l_new, O_new
全部块结束: O /= l
```

causal mask：`j > i` 的位置直接跳过。

**验收**：
- 与 torch 三步参考实现 allclose(1e-3)（mask 要对齐）
- 画出「标准做法 vs 在线 softmax」的显存流量对比图
- 能回答：省的不是计算，是**显存往返**（计算量相同）

**面试考点**：FlashAttention 的核心思想就在这题。能讲清在线 softmax 的修正公式，就具备论文级理解。

---

## 题5.5 PyTorch 自定义扩展（工程闭环）

**文件** `infra/p55_ext.py`

**题目**：把题5.1 的 softmax 用 `torch.utils.cpp_extension.load_inline` 封装成 `my_softmax(x)`，与 torch 原生 benchmark。

```python
from torch.utils.cpp_extension import load_inline

cpp_src = "torch::Tensor softmax_rows(torch::Tensor x);"
cuda_src = r"""
#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

/// TODO: 粘贴题5.1 的 softmaxRows kernel

torch::Tensor softmax_rows(torch::Tensor x) {
  auto y = torch::empty_like(x);
  int rows = x.size(0), cols = x.size(1);
  // TODO: softmaxRows<<<rows, 256>>>(x.data_ptr<float>(),
  //                                   y.data_ptr<float>(), cols);
  return y;
}
"""
mod = load_inline(name="my_softmax", cpp_sources=cpp_src,
                  cuda_sources=cuda_src, functions=["softmax_rows"], verbose=True)

x = torch.randn(4096, 40960, device="cuda")
print("allclose:", torch.allclose(mod.softmax_rows(x), torch.softmax(x, -1), atol=1e-5))

import torch.utils.benchmark as bench
t1 = bench.Timer(stmt="torch.softmax(x, -1)", globals={"x": x}).blocked_autorange()
t2 = bench.Timer(stmt="mod.softmax_rows(x)", globals={"mod": mod, "x": x}).blocked_autorange()
print(f"torch: {t1.mean*1e3:.3f} ms | mine: {t2.mean*1e3:.3f} ms")
```

**验收**：allclose 通过 + benchmark 表 + 能讲清 `load_inline` 做了什么（编译 → so → pybind 包装）。

**面试考点**：AI Infra 工程闭环——「我能把 kernel 变成 PyTorch 可用算子并量化收益」，这是推理优化岗的日常工作方式。

---

## 总复盘

写一份约 2000 字的总结，必须包含：

1. **三个数字故事**
   - 转置带宽：___ → ___ GB/s（×___）
   - GEMM 阶梯：___ → ___ TFLOPS（达 cuBLAS ___%）
   - softmax / flash attention：显存流量省了 ___
2. **一张自己画的 GPU 内存层级图**（标注周期量级）
3. **每道题一句"如果再来一次我会怎么改"**

这份文档就是面试项目自述的底稿——每个论断背后都有你亲手跑出来的数字。
