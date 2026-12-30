# CUDA 题目驱动学习 · 总览与 Kaggle 环境

> 目标：6 周，题目驱动，从 hello world 练到能写 AI Infra 级 kernel（softmax / GEMM / FlashAttention 简化版）。
> 运行在 Kaggle **T4 ×2**（sm_75）上。**重要**：Kaggle 现在预装 CUDA 13.0，已彻底移除 sm_70 及更老架构（含 P100 的 sm_60）的编译支持——`nvcc -arch=sm_60` 会直接报 `Unsupported gpu architecture`。所以**必须选 T4，不能选 P100**。
> **学习/写代码时不开 GPU**，攒到一批后集中 1–2 小时开 GPU 批量编译运行——每周 30h 免费额度足够。
> 课程章节严格照你给的列表，不增不减。

---

## 1. 核心策略：「CPU 学习周 + GPU 集中运行」

**只有两类工作需要 GPU**：
1. 编译运行 `.cu` 程序（`nvcc` + `./exe`）
2. 性能计时（`cudaEvent`、`nsys`）

**以下全部在 CPU 模式完成，不算 GPU 时间**：
- 读题、想算法、写 `.cu` 代码、改代码（Kaggle notebook 的 cell 编辑本身不耗 GPU）
- `nvcc -ptx` / `cuobjdump -sass` / `--ptxas-options=-v`（**纯编译期**，不需要 GPU）
- 手动算索引、occupancy、带宽公式
- 读 CUDA C++ Programming Guide / 课程讲义

**操作流程（每次打开 Kaggle 的固定动作）**：

```
① 打开 kaggle.com → 新建 Notebook → 右上角 Settings → Accelerator 选 None
   → 开始一周的「CPU 学习 + 写代码」

② 攒够本周全部 .cu 文件（5–10 道题）后
   → Settings → Accelerator 切换到 GPU T4 ×2
   → 切换瞬间开始计时
   → 批量 nvcc + 运行 + 计时 + 对拍 + 贴数字进笔记
   → 跑完立刻切回 None（计时停止）
```

> ⚠️ Kaggle 免费版 GPU 是「先到先得排队 + 最长 12h 连续」，每周 30h 总额度。**集中跑效率最高**——一次跑 10 道题比每次切 GPU 跑 1 道题省排队时间。

---

## 2. Kaggle T4 硬件基准（所有性能验收的参照系）

| 项目 | 参数 | 对学习的意义 |
|---|---|---|
| GPU | NVIDIA Tesla T4 (Turing) ×2 | 双卡但做题只用 1 张（`cuda:0`） |
| Compute Capability | **7.5 → 编译参数 `-arch=sm_75`** | 每次编译都要带 |
| CUDA 核心数 | 2560（40 SM × 64） | 算 occupancy 用 |
| 每 SM 最大线程 | 1536 | 算「同时驻留线程」 |
| 每 SM 最多 block | 16 | 小 block 时的上限 |
| 显存 | 16 GB GDDR6 / 卡 | 所有题目都够 |
| 显存带宽 | **理论 320 GB/s，实测合并访存 ≥ 230 GB/s** | 题4.4 / 4.10 的验收线 |
| FP32 峰值算力 | 8.1 TFLOPS | 题5.2 GEMM 的验收线 |
| copy engine | 1 个 / 卡 | 双流重叠有限但可测 |
| nvcc 版本 | CUDA 13.0（Kaggle 预装） | 只支持 sm_75 及更新，`-ptx`/`cuobjdump` 照常可用 |

---

## 3. 第一次打开 Kaggle（照抄即可）

### 3.1 基础环境（首次，CPU 模式）

```python
# 新建 notebook 后，先 Settings → Accelerator = None
!nvcc --version    # CPU 模式下 nvcc 也能用！编译期操作不需要 GPU
```

### 3.2 切到 GPU T4 后（需要运行程序时）

```python
# 切到 GPU T4 ×2，等 30–60 秒启动完成
!nvidia-smi
import torch
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name} | SM数: {p.multi_processor_count} | 显存: {p.total_memory/1e9:.1f} GB")
print(f"SM: {p.major}.{p.minor} → 编译参数 -arch=sm_{p.major}{p.minor}")
print(f"每SM最大线程: {p.max_threads_per_multi_processor}")
print(f"每SM最多block: {p.max_blocks_per_multi_processor}")
```

### 3.3 文件持久化（跨会话不丢）

Kaggle 的 `/kaggle/working/` 目录会在会话结束时清空。**两种存盘方式**，任选其一：

**方式 A：挂载 Google Drive（推荐，免费稳定）**

```python
from google.colab import drive   # Kaggle 同样能用
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/cuda_learning'
import os; os.makedirs(BASE, exist_ok=True)
```

**方式 B：Kaggle Dataset（完全在 Kaggle 生态内，不用 Google 账号）**

1. 跑完程序后，File Browser → `working/` → 右上角「+ New Dataset」→ 命名 `cuda-learning-state`
2. 下次会话：`Add Dataset` → 搜索自己的 `cuda-learning-state` → 挂载到 `/kaggle/input/cuda-learning-state/`，然后 `cp -r` 到 `/kaggle/working/`

> **建议用方式 A**，一次配置后再也不用管存盘。

### 3.4 可选：`%%cuda` 魔法

Kaggle 的 `nvcc4jupyter` 偶尔有路径问题，**推荐始终用 `!nvcc ... && ./xxx`** 命令行方式，稳定可控。

---

## 4. 全阶段复用工具代码（utils.cuh）

创建后所有题 `#include "utils.cuh"`：

```python
%%writefile /kaggle/working/cuda_learning/utils.cuh
#ifndef UTILS_CUH
#define UTILS_CUH
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                    \
  do {                                                                      \
    cudaError_t err__ = (call);                                             \
    if (err__ != cudaSuccess) {                                             \
      printf("CUDA error: %s (%s:%d)\n", cudaGetErrorString(err__),         \
             __FILE__, __LINE__);                                           \
      exit(EXIT_FAILURE);                                                   \
    }                                                                       \
  } while (0)

template <typename F>
float time_ms(F&& f) {
  cudaEvent_t s, e;
  CUDA_CHECK(cudaEventCreate(&s));
  CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(s));
  f();
  CUDA_CHECK(cudaEventRecord(e));
  CUDA_CHECK(cudaEventSynchronize(e));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
  CUDA_CHECK(cudaEventDestroy(s));
  CUDA_CHECK(cudaEventDestroy(e));
  return ms;
}
#endif
```

---

## 5. 每道题的 6 步闭环（标注哪些需要 GPU）

| 步骤 | 动作 | 需要 GPU？ | 说明 |
|---|---|---|---|
| ① 写 kernel | 想线程分布、写 `.cu` 代码 | ❌ | Kaggle CPU 模式下编辑 |
| ② 静态检查 | `nvcc -ptx` / `cuobjdump -sass` / `--ptxas-options=-v` | ❌ | 纯编译期，**nvcc 在 CPU 模式下也能跑** |
| ③ 编译运行 | `nvcc -O2 -arch=sm_75 ... && ./xxx` | ✅ | 切 T4 |
| ④ 对拍 | 和 PyTorch `allclose` | ✅ | PyTorch CUDA 张量需要 GPU |
| ⑤ 计时 | `cudaEvent` 换算 GB/s 或 TFLOPS | ✅ | 切 T4 |
| ⑥ 复盘 | 3 句话：瓶颈 / 改动 / 数字 | ❌ | 写进笔记 |

**关键 insight**：步骤 ② 是"预编译期把关"——在切 GPU 之前就用 `nvcc -ptx` 确认 kernel 能编过，避免切 GPU 后才发现语法错误浪费时间。

---

## 6. 章节-题目-文件 映射表（学习骨架）

按你给的课程章节顺序推进，每节配一道题、一个 `.cu` 文件：

| 课程章节 | 题目 | 文件 | 文档 | GPU 必需度 |
|---|---|---|---|---|
| 2.1 从 C++ 到 CUDA | 题2.1 把 CPU 向量加法改写成 CUDA | `ch2/p21_first_kernel.cu` | 01 | ⭐ 必须跑起来验证 |
| 2.2 核函数 | 题2.2 核函数约束实验 | `ch2/p22_kernel_rules.cu` | 01 | ⭐ 触发三条编译报错（CPU 模式就能做） |
| 2.3 线程模型 | 题2.3 打印线程坐标 | `ch2/p23_thread_model.cu` | 01 | ⭐ 看线程输出 |
| 2.4 全局索引计算 | 题2.4 一维/二维/三维索引互算 | `ch2/p24_index.cu` | 01 | ⭐ 手算 + printf 验证 |
| 2.5 nvcc 与计算能力 | 题2.5 多架构编译 + PTX/SASS 对比 | `ch2/p25_nvcc.cu` | 01 | ❌ **全是 -ptx / cuobjdump，CPU 模式完成** |
| 2.6 兼容性问题 | 题2.6 架构不匹配的报错实验 | `ch2/p26_compat.cu` | 01 | ⭐ 跑 sm_70 / sm_89 / sm_75 对照 |
| 3.1 矩阵加法程序 | 题3.1 二维矩阵加法 | `ch3/p31_matadd.cu` | 02 | ⭐ 对拍 + 计时 |
| 3.2 错误检查 | 题3.2 错误注入 + `CUDA_CHECK` 宏 | `ch3/p32_error.cu` | 02 | ⭐ 触发 illegal memory access |
| 3.3 计时 | 题3.3 `cudaEvent` 三段计时 | `ch3/p33_timing.cu` | 02 | ⭐⭐ 核心技能 |
| 3.4 运行时 GPU 信息查询 | 题3.4 deviceQuery 硬件报告 | `ch3/p34_devicequery.cu` | 02 | ⭐ |
| 3.5 组织线程模型 | 题3.5 grid-stride + block 调优 | `ch3/p35_gridstride.cu` | 02 | ⭐⭐ 扫描 block 大小 |
| 4.1 GPU 硬件资源 | 题4.1 硬件资源清单 + occupancy | `ch4/p41_hw.cu` | 03 | ⭐ |
| 4.2 内存模型概述 | 题4.2 四类内存延迟对比 | `ch4/p42_memmodel.cu` | 03 | ⭐⭐ |
| 4.3 寄存器与本地内存 | 题4.3 寄存器溢出（spill）实验 | `ch4/p43_register.cu` | 03 | ⭐（`--ptxas-options=-v` 在 CPU 模式能做） |
| 4.4 全局内存 | 题4.4 合并访存转置 | `ch4/p44_transpose.cu` | 03 | ⭐⭐⭐ 全课程最重要的性能题 |
| 4.5 共享内存 | 题4.5 tiled matmul + bank conflict | `ch4/p45_shared.cu` | 03 | ⭐⭐⭐ |
| 4.6 常量内存 | 题4.6 `__constant__` 广播 | `ch4/p46_constant.cu` | 03 | ⭐ |
| 4.7 GPU 缓存 | 题4.7 stride 缓存效果 | `ch4/p47_cache.cu` | 03 | ⭐⭐ |
| 4.8 计算资源分配 | 题4.8 occupancy 扫描 | `ch4/p48_occupancy.cu` | 03 | ⭐⭐ |
| 4.9 延迟隐藏 | 题4.9 ILP + 多流并发 | `ch4/p49_latency.cu` | 03 | ⭐⭐ |
| 4.10 避免线程束分化 | 题4.10 归约 v1/v2/v3 | `ch4/p410_divergence.cu` | 03 | ⭐⭐⭐ |
| 实战 | 题5.1–5.5 softmax / GEMM / LayerNorm / FlashAttention / PyTorch 扩展 | `infra/*.cu`、`infra/p55_ext.py` | 04 | ⭐⭐⭐ 全是性能题 |

---

## 7. Kaggle 里的文件组织

**一题一文件**，和 Colab 时期一样：

```
/kaggle/working/cuda_learning/
├── utils.cuh
├── ch2.ipynb
├── ch2/
│   ├── p21_first_kernel.cu
│   ├── p22_kernel_rules.cu
│   └── ...
├── ch3.ipynb + ch3/
├── ch4.ipynb + ch4/
└── infra.ipynb + infra/
```

每个 notebook 两种 cell 交替：

```python
# cell A：写代码（CPU 模式就能做）
%%writefile /kaggle/working/cuda_learning/ch2/p21_first_kernel.cu
#include "../utils.cuh"
// ... 题目代码
```

```python
# cell B：编译运行（切 T4 后执行）
import os; os.chdir('/kaggle/working/cuda_learning/ch2')
!nvcc -O2 -arch=sm_75 p21_first_kernel.cu -o p21 2>&1   # 2>&1 把 stderr 并到 stdout，方便看
!./p21
```

---

## 8. 六周日程（含 GPU 时间分配）

**每周 GPU 预算**：30h（Kaggle 免费额度）→ 每周实际需要 ≤ 10h，省下来的留到实战阶段。

**核心节奏**：每天 CPU 工作 2–4 小时（写代码、读讲义、手动算），每周集中 1–2 次、每次 2–3 小时切 T4 批量运行本周全部题目。

| 周 | 章节 | 周 GPU 时间 | 每日 CPU 工作 | 周末 GPU 集中运行 | 验收标准 |
|---|---|---|---|---|---|
| **1** | 第2章 基础 2.1–2.6 | **~6h** | D1–D5 写 6 题模板 + 手动算索引 + 读 nvcc 编译链 | 周末切 T4 跑 6 题 + 记录数字 | 2.1 PASS、2.5 全产物贴笔记、2.6 三组对照都跑过 |
| **2** | 第3章 程序结构 3.1–3.5 | **~8h** | D1–D5 写 5 题模板 + 写 CHECK_SYNC/CHECK_LAUNCH 宏 | 周末切 T4 跑 5 题 + deviceQuery 输出贴笔记 | 3.2 能亲口说"不加 sync 拿不到错误"、3.3 三段计时都报出带宽 |
| **3** | 第4章 内存（上）4.1–4.4 | **~6h** | D1–D5 写 4 题模板 + 读内存层级讲义 | 周末切 T4 跑 4 题 + 测转置带宽 | 4.4 转置 ~80 → **≥ 230 GB/s** |
| **4** | 第4章 内存（下）4.5–4.10 | **~6h** | D1–D5 写 6 题模板 + 读 occupancy / 分化讲义 | 周末切 T4 跑 6 题 + 测归约带宽 | 4.10 shuffle 版 **≥ 200 GB/s** |
| **5** | 实战 5.1–5.3 | **~6h** | D1–D5 写 softmax / GEMM v0–v2 / LayerNorm 模板 | 周末切 T4 跑 3 题 + 对拍 PyTorch | 5.1 allclose、5.2 GEMM v2 **≥ 5 TFLOPS** |
| **6** | 实战 5.4–5.5 + 复盘 | **~4h** | D1–D5 写 FlashAttention + PyTorch 扩展 + 整理性能数字 | 周末切 T4 跑最后 2 题 + 写全课程总结 | 5.4 allclose、5.5 benchmark 表成型 |
| **合计** | | **~36h** | | | 30h 周额度完全够；**第 5–6 周可以用 Kaggle 加速卡（升级 Kernel = 更快队列 + 更高优先级，免费版也能开）** |

---

## 9. 总检查清单（按 T4 校准的验收线）

- [ ] 徒手写出向量加法 kernel，不查资料
- [ ] 能解释 `<<<grid, block>>>` 每个参数与 T4 硬件的映射（40 SM × 1536 线程）
- [ ] 能解释合并访存，转置 v1 ~80 → v2 **≥ 230 GB/s**
- [ ] 能写无 warp 发散的归约，说出 `__shfl_down_sync` 的作用
- [ ] 能解释 shared memory 的 bank conflict 及 +1 padding
- [ ] GEMM 阶梯：naive(~0.8) → tiled(~3.5) → register分块(~5.5 TFLOPS)，每级讲清为什么快
- [ ] 能讲 FlashAttention 的在线 softmax 为什么省显存往返
- [ ] 会用 `cudaEvent` 计时 + `nsys` 看时间线；知道 Kaggle 上 `ncu` 因 PERF 权限常不可用
- [ ] 会用 `torch.utils.cpp_extension.load_inline` 把 kernel 接进 PyTorch

---

## 10. 面试叙事主线（学完即得的三条故事）

1. **合并访存**：转置 80→230+ GB/s 的实验 → 引申"PyTorch 里 transpose 后为什么要 `.contiguous()`"
2. **GEMM 阶梯**：手写 GEMM 从 ~0.8 优化到 ~5.5 TFLOPS → 引申"cuBLAS 不是魔法，是 shared 分块 + 寄存器分块 + 指令级并行"
3. **FlashAttention**：在线 softmax 消除 N×N 中间矩阵 → AI Infra 推理优化的核心叙事

---

## 11. CUDA 13.0 的三个坑（Kaggle 特有，务必先读完）

| 坑 | 现象 | 处理 |
|---|---|---|
| **不支持 sm_70 及更老** | `nvcc -arch=sm_60` → `nvcc fatal : Unsupported gpu architecture 'compute_60'` | 只能 `-arch=sm_75`；因此 **P100 加速器不可用**，必须选 T4 ×2 |
| **P100 物理卡还挂在列表里** | 选了 P100 后 `nvcc` 编不出能跑的二进制（sm_75 cubin 的 major 7 > 6） | 别选 P100；若误选，切回 T4 |
| **双卡但只当单卡用** | `nvidia-smi` 显示 2 张 T4 | 代码里固定 `cudaSetDevice(0)`；本课程不做多卡 |
| T4 无 Tensor Core 的 FP32 下限 | FP32 峰值 8.1 TFLOPS，手写 GEMM 追到 5.5 已是 70–80% | 别拿 H100 的数字当参照系 |
