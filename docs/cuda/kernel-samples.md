# CUDA_Kernel_Samples 学习路线与技术细节

仓库已 clone 到本地 `kernel_samples/repo/`，1156 star，最后一次更新 2025-08。

## 一、这个仓库解决什么问题

它是一条**从单元素到矩阵乘的完整 kernel 演进链**，每个目录都在回答同一个问题：*同一个计算，访存方式换一换，性能差多少倍，为什么。*

| 目录 | 核心问题 | 技术点 | 和你已有项目的重叠 |
|---|---|---|---|
| `example/` | 环境 | grid/block 配置、cudaDeviceProp、cuBLAS 调用 | 无（新） |
| `elementwise/` | 最简并行 | grid-stride loop、向量化 | 与 `projetc` 的 add 部分重叠 |
| `reduce/sum` | 归约 | 交错寻址 vs 连续寻址、warp shuffle、多 block 二次归约 | 部分重叠（你写过 `block_sum`） |
| `reduce/max` | 归约变体 | 三目 + NaN 语义 | 重叠 |
| `reduce/softmax` | 数值稳定 | max-subsume、shared 复用 | **重叠度最高**（你写过 online 版） |
| `reduce/softmax_matrix` | 二维 softmax | 行/列方向访存的巨大差异 | 新（列方向是难点） |
| `gemv/sgemv_k32` | 访存受限 | 为什么 decode 阶段打不满算力 | **新，且直接对应 LLM decode** |
| `transpose` | 访存模式 | bank conflict、tile、padding、向量化 | **新，bank conflict 最经典的题** |
| `sgemm/` | 计算密集 | 7 级递进：shared → 线程分块 → 双缓冲 | 你只有 3 级，这里多 4 级 |

**结论：`transpose`、`gemv`、`sgemm` 的后半段是真正的新东西，其余是巩固。**

## 二、路线（10 个阶段）

每个阶段的验收标准是三条：① `nvcc` 编译通过且无 warning；② SASS 里能看到预期的访存位宽；③ 有卡时跑出数字并与基线对比。**没有 GPU 时至少完成 ①②**。

| 阶段 | 内容 | 动手写什么 | 要能回答 |
|---|---|---|---|
| 1 | `example/hello_cuda` + `cuda_info` | 跑通，打印 SM 数、shared/block、warp size | 为什么 `blockDim` 不是越大越好 |
| 2 | `elementwise/add` | 写标量版 → `float4` 版 | 向量化后为什么没快 4 倍 |
| 3 | `reduce/sum` 前 3 个 kernel | 交错寻址 → 连续寻址 → warp shuffle | 交错寻址为什么会 bank conflict |
| 4 | `reduce/sum` 后半 | 一 block 一归约 → 多 block 二次归约 → 向量化 | 为什么不能全用 atomic |
| 5 | `reduce/max` + `reduce/softmax` | 自己写一遍，和 `projetc` 的 fused 版对照 | 为什么必须先减 max |
| 6 | `reduce/softmax_matrix` | 按行、按列各写一版 | 列方向为什么慢 5~10 倍 |
| 7 | `transpose` | naive → shared tile → padding+1 → 向量化 4×4 | padding 那一个 `+1` 到底解决了什么 |
| 8 | `gemv/sgemv_k32` | 按 k=32 分块、warp 级归约 | 为什么 GEMV 是带宽瓶颈，N 大也救不了 |
| 9 | `sgemm` kernel1~4 | naive → shared tiling → blocktile | tile 大小如何决定算术强度 |
| 10 | `sgemm` kernel5~7 | 寄存器分块 → 双缓冲 → 128×128 | 双缓冲把什么隐藏掉了 |

**节奏建议**：一个阶段写两遍（第一遍照着代码写，第二遍关掉参考默写），再做一次参数实验（改 tile 大小、改 block 大小），观察数字或寄存器数的变化。

## 三、技术细节拓展

### 3.1 Grid-stride loop 为什么是标准写法

```cpp
for (int i = blockIdx.x * blockDim.x + threadIdx.x;
     i < n;
     i += blockDim.x * gridDim.x)
```

三个理由：

1. **线程数不依赖 n**，n 从 1 到 1e9 都能用同一份代码
2. **每个线程访问的地址间隔是 `gridDim*blockDim`**，相邻线程仍然相邻，合并访存不破坏
3. **尾部判断只做一次**（用 `i < n`），比 `if (i < n)` 包住整个 kernel 更省分支

代价：当代数量大时，每个线程的循环次数多，指令开销占比上升。此时应该增大 grid 而不是减小 loop。

### 3.2 Reduce 的三种访存模式（本仓库最值得反复看的部分）

**模式 A：交错寻址（interleaved）**

```cpp
for (int s = 1; s < blockDim.x; s *= 2)
    if (tid % (2*s) == 0) tid += s;   // 索引跳着走
```

问题：同一 warp 内活跃线程的地址是 `tid`、`tid+s`，**间隔 s**。当 s 较小时，多个线程落到同一个 shared bank，产生 bank conflict；而且只有一半线程活跃，利用率 50%。

**模式 B：连续寻址（sequential）**

```cpp
for (int s = blockDim.x / 2; s > 0; s >>= 1)
    if (tid < s) smem[tid] += smem[tid + s];
```

活跃线程是 `0..s-1`，地址连续，**无 bank conflict**；且前半段线程连续活跃，warp 利用率高。

**模式 C：warp shuffle（无 shared memory）**

```cpp
for (int o = 16; o > 0; o >>= 1)
    v += __shfl_down_sync(0xffffffff, v, o);
```

零 smem、零 `__syncthreads()`，一次归约只要 5 条 shuffle。你 `projetc` 里写的 `block_sum` 就是 B+C 的组合。

**三者的性能差**：在 A100 上，1M 元素求和，A≈B 的 1/2，C 是 B 的 1.5~2 倍。这个差距全部来自 bank conflict 和同步开销，与算法无关。

**多 block 归约的两种收尾**：

| 方案 | 做法 | 适用 |
|---|---|---|
| atomicAdd | 每个 block 的 0 号线程直接 `atomicAdd(&out, partial)` | 元素多、block 少；**但 fp32 atomic 不可复现** |
| 二阶段 | 每个 block 写 `partial[blockIdx]`，再起一个 kernel 归约 | 需要结果确定性；PyTorch 的 `sum` 走这条 |

“不可复现”这件事在深度学习里很致命：同一个输入两次求和结果可能不同，会让调试和对比实验失效。

### 3.3 Transpose：一个 `+1` 值多少

naive 转置：

```cpp
out[x*N + y] = in[y*M + x];
```

读是合并的（相邻线程读相邻地址），**写是跨步的**——相邻线程写到相距 N 个元素的位置，每次写都触发一个独立的内存事务，有效带宽可能只有峰值的 1/10。

shared tile 版（32×32）：

```cpp
__shared__ float tile[32][32];
tile[ty][tx] = in[(blockIdx.y*32+ty)*N + blockIdx.x*32+tx];   // 读：合并
__syncthreads();
out[(blockIdx.x*32+ty)*M + blockIdx.y*32+tx] = tile[tx][ty];  // 写：合并
```

读和写都变成连续的，但**新的问题出现在 shared memory**：`tile[tx][ty]` 这一步，`tx` 在变而 `ty` 固定，也就是**同一列**。32×32 的数组，行宽 32 个 float = 32 个 bank，同一列的所有元素落在**完全相同的 bank** → 32 路 bank conflict，转置又白做了。

解决：把行宽改成 33。

```cpp
__shared__ float tile[32][33];   // 只多 4 字节
```

此时同一列的元素 `tile[0][ty]`、`tile[1][ty]`… 的偏移是 `ty, 33+ty, 66+ty…`，对 32 取模后是 `ty, ty+1, ty+2…`，**均匀铺满 32 个 bank**。

**这一个 `+1` 是整节课的核心**。而且它在 SASS 里看不出来、编译也不报错——只能靠推理或 ncu 的 bank conflict 计数发现。面试被问“你怎么知道 padding 有用”，正确回答是“我测过 before/after 的 bank conflict 计数”。

再进一步是**向量化 4×4**：每个线程负责 4×4 的块，用 `float4` 读写，把 32×32 的 tile 变成 32×8 的 `float4` 块，事务数再降一半。

### 3.4 GEMV：为什么 decode 阶段永远打不满

`y = A·x`，A 是 `[M, K]`，x 是 `[K]`。

- 计算量：`2MK` FLOP
- 访存量：`4MK` 字节（只读 A，x 被复用）
- 算术强度 = `2MK / 4MK = **0.5 FLOP/Byte**

而 GPU 的机器平衡点是 15~25。**差 30~50 倍**，所以 GEMV 永远趴在带宽墙上，M 再大也没用。

这解释了 LLM decode 的核心矛盾：每生成一个 token，都要把所有权重从 HBM 搬一遍，算力几乎全闲。所有 decode 优化（批次合并、权重量化、投机解码）本质都是在**提高每次搬运的产出**。

优化手段：

| 手段 | 原理 |
|---|---|
| warp 一行的 k=32 分块 | 让一个 warp 内部的 32 个线程各读一个元素，一次 coalesced 读完 |
| `float4` 加载 | 每线程 16 字节，减少指令数 |
| split-K + 二次归约 | K 很大时，拆成多个 block 分别算部分和，再合并 |
| 合并 batch | M 个请求共用一次权重读取，强度变成 `0.5 × batch` |

最后一条是 continuous batching 的数学依据，**这句话可以直接用在面试里**。

### 3.5 SGEMM 的 7 级递进

| 级 | 关键动作 | 提升的来源 |
|---|---|---|
| 1 | naive：一线程一输出 | 基线，K 维全走 global |
| 2 | shared memory tiling | 把重复读取的 A/B 块搬到片上，访存量从 O(N³) 降到 O(N²) |
| 3 | 1D blocktile | 每个 block 算 64×64，线程沿一维展开 |
| 4 | 2D blocktile | 线程二维展开，block 内负载更均衡 |
| 5 | 寄存器分块（如 8×8） | 一个 shared 值被复用 8 次，**算术强度提升 8×** |
| 6 | 双缓冲 / `cp.async` | 计算当前块的同时预取下一块，隐藏访存延迟 |
| 7 | 128×128 + 向量化 + 展开 | 综合，接近 cuBLAS 的 80~90% |

**双缓冲到底隐藏了什么**：没有双缓冲时，循环结构是“加载 → 同步 → 计算 → 同步”，加载期间 SM 的 FMA 单元完全空闲。双缓冲把“加载下一块”和“计算当前块”重叠，让访存延迟被计算填满。

```cpp
// 无缓冲：串行
load(tile0); __syncthreads(); compute(tile0); __syncthreads();
load(tile1); __syncthreads(); compute(tile1); ...

// 双缓冲：重叠
load(tile0);
for k:
    __syncthreads();
    if (k+1 < K) load_async(tile[(k+1)%2]);   // cp.async 不阻塞
    compute(tile[k%2]);
```

`cp.async`（Ampere 起）的关键是**加载不经过寄存器**，直接 global → shared，省掉一轮寄存器中转，也就能真正做到“后台进行”。

你 `projetc` 的 `sgemm_reg` 是第 5 级，130 寄存器、0 spill、25% 占用率。**第 6 级就是你下一步最该补的东西**，也是 Triton 用 `num_stages=3` 自动帮你做的那件事——这正好解释了你看到的“Triton 11.3 TFLOPS vs 手写 7.6 TFLOPS”的差距。

### 3.6 怎么做性能分析（有卡时）

先跑计时，再跑 ncu，只看四个指标：

| 指标 | 含义 | 期望 |
|---|---|---|
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | 显存带宽利用率 | 访存型 kernel 应 > 70% |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | 计算利用率 | 计算型 kernel 应 > 60% |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` | shared bank conflict 次数 | transpose padding 前后应显著下降 |
| `smsp__warps_active.avg.pct_of_peak_sustained_active` | 实际占用率 | 与理论值对比，差太多说明寄存器或 smem 受限 |

命令：

```bash
ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
  --launch-skip 5 --launch-count 1 ./your_kernel
```

判断逻辑只有一条：**两个 throughput 谁高，谁就是瓶颈**。带宽高、计算低 → 访存受限，优化方向是减少字节数（融合、量化、tiling）；反过来 → 计算受限，优化方向是提高 ILP、用 Tensor Core。

### 3.7 和 `projetc` 怎么分工

| 内容 | 放哪 |
|---|---|
| 单个 kernel 的多版本对比、理解演进 | `kernel_samples` |
| 工程化：Triton 对照、benchmark 框架、pytest、Roofline 表 | `projetc` |
| 简历上的“优化能力”叙事 | 用 `projetc`（有完整数据和 README） |
| 面试被追问“这个 kernel 还有哪些写法” | 用 `kernel_samples` 的 7 级递进回答 |

**不要重复劳动**：`reduce/softmax` 你已经写过更难的 online 版，这里的版本直接看、不重写；把时间花在 `transpose`、`gemv`、`sgemm 5~7` 上。

## 四、产出物建议

每完成一个阶段，在 `kernel_samples/notes/` 下记三条：

1. **改了什么**（一句话）
2. **数字/资源变化**（带宽、GFLOPS、寄存器数、或 SASS 差异）
3. **为什么**（一句话，指向具体机制：bank conflict / 算术强度 / 延迟隐藏）

一个阶段三条，十个阶段就是三十条——这就是你面试时能脱口而出的素材。
