# 第4章 · GPU 硬件与内存模型（题4.1–4.10）

> 对应课程 4.1–4.10。这是整门课的核心：**GPU 程序 90% 的时间在等内存**。
> 本阶段所有题目都在量化同一件事——让每个字节从显存搬运的次数最少。

> **章号说明**：课程目录里 4.8 缺号、4.9 出现了两次（「4.9 计算资源分配」和「4.9 延迟隐藏」）。本文档按内容重排为 **4.8 计算资源分配 / 4.9 延迟隐藏 / 4.10 避免线程束分化**，与目录逐条对应，照做即可。

---

## 内存层级速查（做题前先记住）

| 层级 | 位置 | 延迟量级 | 谁可访问 | 容量 |
|---|---|---|---|---|
| 寄存器 | SM 内 | ~1 周期 | 单线程私有 | 每 SM 65536 个 |
| 共享内存 shared | SM 内 | ~20–30 周期 | block 内共享 | 每 SM 64 KB |
| L1 / L2 缓存 | SM / 芯片 | ~30 / ~200 周期 | 硬件自动 | L2 约 4 MB |
| 全局内存 global | HBM | ~400–600 周期 | 所有线程 | 16 GB |
| 常量内存 constant | 芯片 | 命中时极快（广播） | 所有线程只读 | 64 KB |
| 本地内存 local | 全局内存里 | 同 global | 单线程私有 | 溢出时使用 |

---

## 题4.1 GPU 硬件资源

**章节 4.1** ｜ 文件 `ch4/p41_hw.cu`

**知识点**：SM（流多处理器）是 GPU 的基本计算单元；一个 SM 内部有 warp 调度器、寄存器堆、shared memory。

**题目**：用题3.4 的 `cudaDeviceProp` 结果，回答四个问题（写进笔记，不用写代码）：

1. T4 有 40 个 SM，每 SM 最多 1536 线程 → **同时驻留上限多少线程？**
2. 我启动 100 万个线程，实际同时在跑多少？剩下的在哪？（答：排队等调度）
3. 每 SM 有 65536 个寄存器，若每个线程用 32 个 → 单 SM 最多多少线程？和 1536 取小
4. 每 SM 有 64 KB shared，若每 block 用 32 KB → 单 SM 最多驻留几个 block？

配一个小程序验证第 3 问（用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor`）：

```cpp
#include "utils.cuh"

__global__ void tiny(float* p) { p[threadIdx.x] = 1.0f; }

int main() {
  int numBlocks = 0;
  // TODO: 调用 cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, tiny, 256, 0)
  // TODO: 打印 numBlocks，并乘以 256 得到每 SM 驻留线程数
  // TODO: 打印 SM 数，相乘得到"同时驻留线程总数"
  return 0;
}
```

**验收**：四个问题都能用具体数字回答，且程序输出与手算一致。

**面试考点**："SM 是什么"是必考题。一句话版本：SM 是 GPU 的核（相当于 CPU 的一个核），内部有 4 个 warp 调度器、寄存器堆和 shared memory；T4 有 40 个。

---

## 题4.2 CUDA 内存模型概述

**章节 4.2** ｜ 文件 `ch4/p42_memmodel.cu`

**知识点**：四类内存（寄存器 / shared / global / constant）的访问代价差异——**用实测数字建立直觉**。

**题目**：写一个"同一份数据反复读"的 kernel，分别从 global、shared、constant 读，对比耗时。

```cpp
#include "utils.cuh"
#define N 4096
#define REPS 1000

__constant__ float c_data[N];

/// @brief 从全局内存反复读：无缓存友好性保证
__global__ void readGlobal(const float* in, float* out) {
  float acc = 0.f;
  for (int r = 0; r < REPS; ++r) acc += in[threadIdx.x];
  out[threadIdx.x] = acc;
}

/// @brief 先装载到 shared 再反复读
__global__ void readShared(const float* in, float* out) {
  __shared__ float s[N];
  // TODO: s[threadIdx.x] = in[threadIdx.x]; 然后 __syncthreads();
  float acc = 0.f;
  for (int r = 0; r < REPS; ++r) acc += s[threadIdx.x];
  out[threadIdx.x] = acc;
}

/// @brief 从常量内存反复读（warp 内 32 个线程读同一地址 → 硬件广播）
__global__ void readConstant(float* out) {
  const volatile float* cp = c_data;   // volatile 阻止编译器把 load 提出循环
  float acc = 0.f;
  for (int r = 0; r < REPS; ++r) acc += cp[0];   // 全 warp 读同一地址 = 1 次访存
  out[threadIdx.x] = acc;
}
```

> ⚠️ 先避一个坑：`for (r...) acc += in[threadIdx.x];` 里的地址**和 r 无关**，编译器会把这次 load 提到循环外，只读一次——三个版本耗时就会一样。把形参写成 `const volatile float* in` 强制每轮真访存；shared 版本则用 `volatile float* sp = s;` 再读 `sp[threadIdx.x]`。

> **预期结果要先知道，否则会怀疑自己写错**：三个版本都"只读两个字"，global 版从第 2 次循环起就命中 L1（约 30 周期），shared 约 20–30 周期——**实测差距只有 1.2–2×，不可能出现教科书上的 20×**。要看到接近 DRAM 的真实延迟（~400–600 周期），必须让工作集远超 L1/L2：把 `in` 换成 64 MB 的大数组，按 `in[(size_t)(i + r * 8192) % n]` 跨步读，让每次访问都 miss。这两种测法都做一遍，你对"缓存"的理解才不是纸面的。

**要填的表**：

| 来源 | 耗时 (ms) | 相对 global 的加速 |
|---|---|---|
| global |  | 1.0× |
| shared |  |  |
| constant（广播） |  |  |

**验收**：
- 三个耗时都测出来，能解释为什么 global 与 shared 的差距远小于"20 倍"的说法（L1 缓存效应），并说清怎么构造出真正 DRAM 受限的对照
- 能解释 constant 的"广播"特性：**同一 warp 内所有线程读同一个地址时，只需 1 次访存**
- 能说出 shared 的额外成本：装载 + `__syncthreads()`（数据只读一次时，用 shared 可能反而更慢）

**面试考点**：这题直接对应"什么时候该用 shared memory"——**数据被重复使用**时才值得搬进 shared。

---

## 题4.3 寄存器和本地内存

**章节 4.3** ｜ 文件 `ch4/p43_register.cu`

**知识点**：寄存器是线程私有最快的存储；寄存器不够用时溢出到 **local memory**（物理上在 global 里，慢几十倍）。

**题目**：故意造一个"寄存器溢出"的 kernel，观察 `--ptxas-options=-v` 输出的 spill 与性能变化。

```cpp
#include "utils.cuh"

/// @brief 使用大量局部变量，制造寄存器压力
/// @note  每个线程维护 64 个 float accumulator
__global__ void heavy(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc[64];
  // TODO: 用循环初始化 acc[0..63]，数据来自 in[i]，保证编译器不能优化掉
  //       提示: acc[k] = in[(i + k) % n];
  float sum = 0.f;
  // TODO: 把 acc 全部累加到 sum，写 out[i]
  out[i] = sum;
}
```

**三个实验**：

```bash
# ① 看基准版本的寄存器用量与 spill
nvcc -arch=sm_75 --ptxas-options=-v p43_register.cu -o p43 2>&1 | grep -E "registers|spill"

# ② 强制限制寄存器数量（模拟核函数可用寄存器变少）
nvcc -arch=sm_75 --maxrregcount=32 --ptxas-options=-v p43_register.cu -o p43_lim 2>&1

# ③ 分别运行两个版本，对比耗时
```

**要填的表**：

| 版本 | 每线程寄存器 | spill stores (bytes) | 耗时 (ms) |
|---|---|---|---|
| 默认 |  |  |  |
| maxrregcount=32 |  |  |  |

**验收**：
- 能观察到 `--maxrregcount` 变小时 spill 增加、耗时变长
- 能解释 local memory 为什么"名字叫 local 但其实在 global"（它是每个线程私有的，但物理位置在显存）
- 能说出寄存器用量如何影响 occupancy（`65536 / (寄存器数 × 线程数)`）

**面试考点**：`--maxrregcount` 和 `__launch_bounds__` 是性能调优的实际手段；"寄存器 spill 会让性能断崖式下跌"是真实踩坑经验。

---

## 题4.4 全局内存（合并访存）

**章节 4.4** ｜ 文件 `ch4/p44_transpose.cu`

**知识点**：**合并访存（coalescing）**——一个 warp 的 32 个线程访问连续 128 字节时只需 1 次内存事务。

**这是全课程最重要的一题**，面试叙事主线 1 的数据来源。

**题目**：4096×4096 转置，两个版本：

**v1 naive**（读合并、写跨步）：

```cpp
/// @brief 朴素转置：写操作跨步，不合并
__global__ void transposeNaive(const float* in, float* out, int n) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;   // 列
  int y = blockIdx.y * blockDim.y + threadIdx.y;   // 行
  if (x < n && y < n) out[x * n + y] = in[y * n + x];
}
```

**v2 coalesced**（shared tile 中转，读写都合并）：

```cpp
#define TILE 32

/// @brief 合并访存转置：shared tile 中转
/// @note  tile[TILE][TILE+1] 的 +1 用于规避 bank conflict
__global__ void transposeCoalesced(const float* in, float* out, int n) {
  __shared__ float tile[TILE][TILE + 1];
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;

  // 第 1 步：读 in，x 方向连续 → 合并
  if (x < n && y < n) tile[threadIdx.y][threadIdx.x] = in[y * n + x];
  __syncthreads();

  // 第 2 步：写 out，换轴后 xt 方向连续 → 合并
  int xt = blockIdx.y * TILE + threadIdx.x;
  int yt = blockIdx.x * TILE + threadIdx.y;
  if (xt < n && yt < n) out[yt * n + xt] = tile[threadIdx.x][threadIdx.y];
}

// launch: dim3 block(TILE, TILE); dim3 grid(n / TILE, n / TILE);
```

**计时与带宽**：

```cpp
float ms = time_ms([&]{ transposeCoalesced<<<grid, block>>>(d_in, d_out, n); });
float gbs = 2.0 * n * n * sizeof(float) / ms / 1e6;   // 读 + 写各一份
printf("%.3f ms  %.1f GB/s\n", ms, gbs);
```

**验收**：
- v1 约 60–90 GB/s（写操作 32 路分散，天然吃不满带宽），v2 ≥ 230 GB/s，加速 ≥ 2.5×
- 能画出 warp 内 32 个线程在 v1 中写入的地址分布（间距 n×4 字节 → 32 次事务）
- 能解释 `+1` padding 为什么能消除 bank conflict（32 个线程落在 32 个不同 bank）

**面试考点**：
- 「PyTorch 里 `x.transpose(0,1)` 之后做 elementwise 运算为什么慢？」——就是这个实验
- 「`.contiguous()` 在干什么？」——把跨步访问重排成连续，恢复合并访存
- 这三句话能串成一个完整的性能故事

---

## 题4.5 共享内存

**章节 4.5** ｜ 文件 `ch4/p45_shared.cu`

**知识点**：shared memory 的协作装载模式；**bank conflict**（32 个 bank，同 warp 访问同 bank 不同地址 → 串行化）。

**题目**：两小题。

**小题 A：tiled 矩阵乘**（shared 的经典用法）

```cpp
#define TILE 32

/// @brief tiled 矩阵乘：C = A × B
__global__ void matmulTiled(const float* A, const float* B, float* C, int n) {
  __shared__ float As[TILE][TILE], Bs[TILE][TILE];
  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.f;

  for (int t = 0; t < (n + TILE - 1) / TILE; ++t) {
    // TODO: 协作装载 A[row][t*TILE + tx] → As[ty][tx]
    // TODO: 协作装载 B[t*TILE + ty][col] → Bs[ty][tx]
    //       注意 n 不整除 TILE 时要判边界
    __syncthreads();
    // TODO: for (k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();   // 防止下一轮装载覆盖还没读完的数据
  }
  if (row < n && col < n) C[row * n + col] = acc;
}
```

**小题 B：bank conflict 对照实验**

```cpp
/// @brief 有 bank conflict：同 warp 32 线程访问同一列的相邻行
__global__ void conflictRead(const float* in, float* out) {
  __shared__ float s[32][32];
  // TODO: 装载 s[ty][tx] = ... 然后 __syncthreads();
  // TODO: out[...] = s[threadIdx.x][0];   // 全部读第 0 列 → 32 路冲突
}

/// @brief 消除冲突：声明 s[32][33]，多一列 padding
__global__ void conflictFree(const float* in, float* out) {
  __shared__ float s[32][33];
  // TODO: 同上，但读 s[threadIdx.x][0] 时地址跨度为 33 → 落在不同 bank
}
```

**验收**：
- tiled 版本比"不用 shared 的三重循环 naive 版"快 ≥3×（自己另写一版做基线；这版就是题5.2 的 v1），能解释加速来源（每个 A/B 元素从 global 读 n 次 → n/TILE 次）
- 两个 `__syncthreads()` 各自防什么，能用一句话说清
- bank conflict 实验能测出耗时差异，并解释 padding 原理

**面试考点**：
- 「shared memory 为什么能加速矩阵乘」= 提高算术强度，把带宽瓶颈转成算力瓶颈
- 「32 个 bank 是怎么划分的」= 地址 / 4 字节 mod 32
- 这两问是 AI Infra 岗位的高频题

---

## 题4.6 常量内存

**章节 4.6** ｜ 文件 `ch4/p46_constant.cu`

**知识点**：`__constant__` 64 KB；初始化用 `cudaMemcpyToSymbol`；**warp 内读同一地址时硬件广播，只需 1 次访存**。

**题目**：对比同一组只读参数分别放 global 和 constant 时的性能。

```cpp
#include "utils.cuh"
#define K 64

__constant__ float c_kernel[K];   // 卷积核放常量内存

/// @brief 用常量内存里的卷积核做一维卷积
__global__ void convConstant(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float sum = 0.f;
  // TODO: for (int k = 0; k < K; ++k) sum += in[i + k] * c_kernel[k];
  out[i] = sum;
}

/// @brief 同样的逻辑，但卷积核从全局内存读
__global__ void convGlobal(const float* in, float* out, const float* k, int n) { /* TODO */ }

int main() {
  // TODO: cudaMemcpyToSymbol(c_kernel, h_kernel, K * sizeof(float)) 拷贝到符号
  // TODO: 两个版本分别计时对比
  return 0;
}
```

**关键实验**：把 kernel 改成"warp 内每个线程读**不同**的 `c_kernel[...]`"，再测一次——**性能优势会消失**，因为广播失效、退化成串行化访问。

**验收**：
- `convConstant` 与 `convGlobal` 的差距通常只有 **10–30%**（K=64、数组很小、global 版也命中 L1 缓存时）。**别期待 2× 以上的加速，测出 2× 反而说明测错了**——constant 的真正价值在大数据量时避免 L1 污染、以及省掉一次 L1 访问延迟
- 实验：当 warp 内地址不同时，constant 的优势消失——能解释原因
- 知道 `cudaMemcpyToSymbol` 与 `cudaMemcpy` 的区别（前者按符号名，后者按地址）

**面试考点**："什么时候该用 `__constant__`"——所有线程读**相同**的少量只读参数（卷积核、滤波器系数、物理常量）。

---

## 题4.7 GPU 缓存

**章节 4.7** ｜ 文件 `ch4/p47_cache.cu`

**知识点**：L1（每 SM，与 shared 共用物理空间）、L2（全芯片共享）；缓存对**有局部性**的访问有帮助。

**题目**：用"访问步长"变化来间接观察缓存效果（Kaggle 上拿不到 ncu 的计数器，用耗时曲线代替）。

```cpp
/// @brief 按 stride 跨步读数组：stride 小 → 命中缓存；stride 大 → 每次都是冷访问
__global__ void stridedRead(const float* in, float* out, int n, int stride) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  // TODO: out[i] = in[(size_t)i * stride % n];  注意对大数组要控制总量
}
```

**实验**：固定总访问次数（比如 1e8），扫 `stride ∈ {1, 2, 4, 8, 16, 64, 256}`，记录耗时曲线。

**要观察的两件事**：
1. stride = 1 时最快（合并访存 + 缓存行命中）
2. stride 增大到某个点后，耗时趋于平台的"随机访问水平"

**验收**：
- 画出 stride-耗时曲线（横轴 stride，纵轴 ms）
- 能解释 L1/L2 命中与 miss 的代价差
- 能说出为什么"循环里按行遍历二维数组比按列快"（行优先存储 → 连续）

**面试考点**：L1 和 shared memory 在物理上是同一块 SRAM，配置上此消彼长——说出这点会加分。

---

## 题4.8 计算资源分配（occupancy）

**章节 4.8** ｜ 文件 `ch4/p48_occupancy.cu`

**知识点**：occupancy = 实际驻留线程 / 最大可驻留线程；受寄存器、shared memory、block 大小共同限制。

**题目**：对一个真实 kernel，扫描 block 大小，画出 occupancy-性能曲线，验证"occupancy 高不等于快"。

```cpp
#include "utils.cuh"

__global__ void work(float* p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = p[i];
  // TODO: 加一段有计算量的循环（比如 100 次 FMA），让访存不再是唯一瓶颈
  p[i] = x;
}

int main() {
  int smCount;
  CUDA_CHECK(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, 0));
  for (int block : {64, 128, 256, 512, 1024}) {
    int active = 0;
    // TODO: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, work, block, 0)
    // TODO: 打印: block = %d, 每SM驻留block = %d, occupancy = %.1f%%
    //       occupancy = active * block / 1536 * 100
    // TODO: 同时测这个 block 下的耗时，一起打印
  }
  return 0;
}
```

**要填的表（T4 参考值）**：

> 别忽略另一条硬限制：T4 每 SM 最多驻留 **16 个 block**。所以 `block=64` 时上限只有 16×64 = 1024 线程（occupancy 66.7%），**小 block 反而被 block 数卡住**——这正是"occupancy 高不等于快、低也不等于慢"的由来。

| block | 每 SM 驻留 block | occupancy | 耗时 (ms) |
|---|---|---|---|
| 64 |  |  |  |
| 128 |  |  |  |
| 256 |  |  |  |
| 512 |  |  |  |
| 1024 | 1 | 66.7% |  |

**验收**：
- occupancy 高的配置**不一定**最快（要能从表里指出来）
- 能解释：block=1024 时每 SM 只能驻留 1 个 block（1536/1024 取整），occupancy 只有 66.7%
- 能说出提升 occupancy 的三个手段：减小 block、减少寄存器、减少 shared

**面试考点**：occupancy 是**必要不充分**条件——够高才能掩盖延迟，但太高也可能浪费（寄存器/缓存变少）。面试里说"我做过 occupancy 扫描，找到拐点"比背定义有说服力。

---

## 题4.9 延迟隐藏

**章节 4.9** ｜ 文件 `ch4/p49_latency.cu`

**知识点**：两种隐藏延迟的手段——**多 warp 并发**（空间）和 **ILP 指令级并行**（时间）。

**题目**：两个实验。

**实验 A：ILP**

同一个 kernel 写两版：每线程算 1 个元素 vs 每线程算 4 个元素（`float4` 向量化），后者用更少的线程完成同样工作。

```cpp
/// @brief 每线程处理 4 个元素：提高 ILP
__global__ void vecAdd4(const float4* a, const float4* b, float4* c, int n4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    // TODO: 一次读 4 个 float，分别相加，一次写回
    //       c[i].x = a[i].x + b[i].x; ... 四个分量
  }
}
```

**实验 B：多流并发**

把两个不相关的大数组拷贝 + 计算，分别用"单流串行"和"两个流并行"执行：

```cpp
cudaStream_t s1, s2;
// TODO: cudaStreamCreate(&s1); cudaStreamCreate(&s2);
// TODO: 把任务A放 s1，任务B放 s2，各自 cudaMemcpyAsync + kernel + cudaMemcpyAsync
// TODO: cudaDeviceSynchronize() 后对比总耗时
```

**验收**：
- 实验 A：`float4` 版比标量版快（带宽提升，因为事务数不变但指令数减少）
- 实验 B：双流总耗时 < 单流串行（拷贝与计算重叠）
- 能解释：T4 的 copy engine 数量很少（单片 1 个），双流并行度有限，但 `cudaMemcpyAsync` 走 copy engine、kernel 走 SM，二者**仍能重叠**——这才是双流能省时间的原因

**面试考点**：
- ILP（指令级并行）与 TLP（线程级并行）的区别与配合
- "多流是怎么提升吞吐的"——把不同流的拷贝和计算交错排布，填满 GPU 的空闲单元
- 这是推理服务 batching/流水线的硬件基础

---

## 题4.10 避免线程束分化

**章节 4.10** ｜ 文件 `ch4/p410_divergence.cu`

**知识点**：**warp divergence**——同一 warp 内线程走不同分支，硬件只能串行执行两条路径。

**题目**：归约求和，三个版本，量化分化代价。

**v1 发散版**（交错寻址，warp 内活跃线程不连续）：

```cpp
__global__ void reduceDivergent(const float* in, float* out, int n) {
  extern __shared__ float s[];
  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + tid;
  s[tid] = (idx < n) ? in[idx] : 0.f;   // 尾块必须补 0，否则会读到越界数据
  __syncthreads();
  for (int stride = 1; stride < blockDim.x; stride *= 2) {
    if (tid % (2 * stride) == 0) s[tid] += s[tid + stride];   // 交错：线程 0,2,4... 活跃
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}
```

**v2 顺序版**（前半线程连续活跃，无分化）：

```cpp
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];   // 连续：0..stride-1 活跃
    __syncthreads();                              // 注意必须在 if 外面
  }
```

**v3 shuffle 版**（v2 归约到 32 个后，最后一个 warp 用寄存器洗牌）：

```cpp
  // 前提：已用 v2 把 block 内结果归约到 s[0..31]
  float val = (tid < 32) ? s[tid] : 0.f;
  for (int offset = 16; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xffffffff, val, offset);
  if (tid == 0) atomicAdd(out, val);
```

**要填的表**：

| 版本 | 耗时 (ms) | 有效带宽 (GB/s) |
|---|---|---|
| v1 发散 |  |  |
| v2 顺序 |  |  |
| v3 shuffle |  | ≥200 |

**验收**：
- v2 比 v1 快 ≥1.3×，v3 再快一档
- 能画出 v1 中一个 warp 在 32 个线程上的活跃分布（一半闲置）
- 能解释 `__syncthreads()` 放在 `if` 里面会导致什么（部分线程到不了屏障 → 死锁/未定义行为）
- 能解释 shuffle：warp 内直接交换寄存器，完全不走内存

**面试考点**：
- 分化的代价公式：一个 warp 走两条分支 = 执行时间 ×2
- 「归约怎么优化」是 CUDA 面试的经典题，三层答案：消分化 → warp shuffle → 合并访存

---

## 第4章复盘（本课程最重要的一页）

写一页《带宽心得》，每条必须带实测数字：

| 招式 | 对应题 | 操作前 | 操作后 | 原理一句话 |
|---|---|---|---|---|
| 合并访存 | 4.4 | ___ GB/s | ___ GB/s |  |
| 共享内存分块 | 4.5 | ___ TFLOPS | ___ TFLOPS |  |
| 常量内存广播 | 4.6 | ___ ms | ___ ms |  |
| 寄存器压力控制 | 4.3 | ___ ms | ___ ms |  |
| 消 warp 分化 | 4.10 | ___ GB/s | ___ GB/s |  |

最后回答一个问题：**这五招的共同本质是什么？**
（参考：让每个字节从显存搬运的次数最少，让每个 warp 的线程做同一件事。）
