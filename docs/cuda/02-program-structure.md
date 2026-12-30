# 第3章 · CUDA 程序结构（题3.1–3.5）

> 对应课程 3.1–3.5。目标：写出一份"工程可用的 CUDA 程序骨架"——错误检查、计时、设备查询、线程组织，这四件事每写一个新 kernel 都要重复一遍，必须练到肌肉记忆。

---

## 题3.1 CUDA 矩阵加法运算程序

**章节 3.1** ｜ 文件 `ch3/p31_matadd.cu`

**知识点**：二维数据在 memory 里的线性存储；二维网格 + 一维下标的换算。

**题目**：`C = A + B`，A/B/C 都是 1024×1024 float，与 CPU 对拍。

**为什么矩阵加法值得单独一题**：它是"二维问题的标准模板"，之后的转置、直方图、甚至 GEMM 的装载环节，下标算法都从这里长出来。

```cpp
#include "utils.cuh"

/// @brief 二维矩阵加法：二维网格，每个线程算一个元素
/// @param A,B 输入矩阵  @param C 输出矩阵
/// @param w 列数  @param h 行数
__global__ void matAdd(const float* A, const float* B, float* C, int w, int h) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col < w && row < h) {
    int idx = row * w + col;    // 行主序展开
    // TODO: C[idx] = A[idx] + B[idx];
  }
}

int main() {
  const int w = 1024, h = 1024;
  const size_t bytes = (size_t)w * h * sizeof(float);
  // TODO: host 分配 + 初始化（A 全 1，B 全 2）
  // TODO: device 分配 + 两次 cudaMemcpy 上行
  dim3 block(32, 32);
  dim3 grid((w + 31) / 32, (h + 31) / 32);
  // TODO: 计时启动 matAdd<<<grid, block>>>
  // TODO: 结果下行 + CPU 对拍 + 释放
  return 0;
}
```

**验收**：
- PASS，且 `grid = (32, 32)`、`block = (32, 32)`
- 对比题2.1 的一维向量加法：同一个数据量，二维版的 grid/block 怎么算
- 试 `block(16,16)` 和 `block(32,32)`，记录耗时差异并解释（提示：warp 是 32 个线程，`32×32` 时 threadIdx.x 方向正好一个 warp 占满一行）

**面试考点**：`block(32,32)` 是 1024 线程（T4 单 block 上限），此时每 SM 只能驻留 1 个 block——这个副作用在题4.8 occupancy 里会完整解释。

---

## 题3.2 CUDA 错误检查

**章节 3.2** ｜ 文件 `ch3/p32_error.cu`

**知识点**：CUDA 错误的**异步性**；`cudaGetErrorString`；kernel 启动错误与执行错误的区别。

**这是本章最容易考、也最容易被忽略的一节。** 核心认知：

> `cudaMalloc` / `cudaMemcpy` 返回的错误是**同步**的，立刻能拿到；
> **kernel 启动错误也是同步的**；
> 但 **kernel 内部执行错误是异步的**——要在 `cudaDeviceSynchronize()` 之后才能拿到。

**题目**：三个实验，逐个体验。

**实验 A：注入非法地址访问**

```cpp
/// @brief 故意写空指针：必然触发 illegal memory access
__global__ void badKernel(float* p) {
  p[threadIdx.x] = 1.0f;   // p 传 nullptr → 写地址 0，必错
}

int main() {
  // 不要用"刚好越界一点点"的地址：那块内存可能还是有效的（同一块显存池），
  // 只有踩到未映射页 / 空指针时才会稳定报 illegal memory access
  badKernel<<<1, 32>>>(nullptr);
  // ① 立刻 cudaGetLastError()  → success（kernel 还没执行完，错误还没上报）
  // ② cudaDeviceSynchronize() 之后再查 → illegal memory access was encountered
  return 0;
}
```

**实验 B：把检查封装成两种宏**

```cpp
/// @brief 检查同步调用（cudaMalloc/cudaMemcpy 等）
#define CHECK_SYNC(call)  CUDA_CHECK(call)

/// @brief 检查 kernel 启动并同步等待：捕获异步执行错误
#define CHECK_LAUNCH()                                                    \
  do {                                                                    \
    CUDA_CHECK(cudaGetLastError());                                        \
    CUDA_CHECK(cudaDeviceSynchronize());                                   \
  } while (0)
```

**实验 C：漏检的代价**

去掉所有检查，跑实验 A 的程序——观察它是怎么"静默返回 0"的（程序看起来成功了，实际上数据全错）。

**验收**：
- 实验 A 能亲口说出「不加 sync 拿不到错误」这件事，并解释原因（kernel 是异步 launch）
- 实验 B 的两个宏能正确捕获对应错误
- 实验 C 能说明为什么生产代码必须检查（静默错误比崩溃更可怕）
- 记住一个后果：一旦发生 illegal memory access，**整个 CUDA context 就废了**，之后所有调用都返回同一个错误——必须重启进程（Kaggle 里是「重新启动运行时」）

**面试考点**：面试官问"你怎么定位 CUDA kernel 的 bug"，标准答案是"先用 `cudaGetLastError` + `cudaDeviceSynchronize` 定位到具体 launch，再用 compute-sanitizer"。可以加分地提一句 `compute-sanitizer --tool memcheck ./prog`。

---

## 题3.3 CUDA 计时

**章节 3.3** ｜ 文件 `ch3/p33_timing.cu`

**知识点**：`cudaEvent` vs `clock()`；为什么要 warmup；如何把耗时换算成带宽。

**题目**：对题2.1 的向量加法，**分三段计时**，并分别算出有效带宽。

```cpp
// 三段计时骨架（复用 utils.cuh 里的 time_ms）
float t_h2d = time_ms([&]{
  CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
});
float t_kernel = time_ms([&]{
  vecAddGpu<<<grid, block>>>(d_a, d_b, d_c, n);
});
float t_d2h = time_ms([&]{
  CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
});

// 带宽换算：GB/s = 字节数 / 时间
printf("H2D : %.3f ms  %.1f GB/s\n", t_h2d, bytes / t_h2d / 1e6);
printf("KERNEL: %.3f ms  %.1f GB/s\n", t_kernel,
       3.0 * bytes / t_kernel / 1e6);   // 读 a、读 b、写 c = 3 份
printf("D2H : %.3f ms  %.1f GB/s\n", t_d2h, bytes / t_d2h / 1e6);
```

**必须做的三次实验**：

| 实验 | 做法 | 要观察的现象 |
|---|---|---|
| 1 | 直接测一次 | 数字不稳定 |
| 2 | 先跑 5 次 warmup 再测 | 数字变小且稳定（GPU 需要"热身"提高时钟） |
| 3 | 测 100 次取平均 | 得到可信基线 |

**验收**：
- 三段耗时都报出来，且 **H2D 带宽 ≈ 12 GB/s 量级、kernel 带宽 ≈ 200+ GB/s**
- 能解释为什么 kernel 比拷贝快几十倍（一个是 PCIe，一个是 HBM）
- 得到结论：**数据量小时，拷贝时间会吃掉全部收益**——这是 AI Infra 里"减少 host-device 往返"的原始直觉

**面试考点**：`cudaEvent` 为什么比 host 端 `clock()` 准？（事件记录在 GPU 的 stream 里，不受 host 调度干扰。）

---

## 题3.4 运行时 GPU 信息查询

**章节 3.4** ｜ 文件 `ch3/p34_devicequery.cu`

**知识点**：`cudaGetDeviceProperties` 返回的每个字段到底对应硬件上的什么。

**题目**：写一个 `mini deviceQuery`，把关键字段全部打印，并填写下方的"硬件档案"。

```cpp
#include "utils.cuh"

int main() {
  int devId = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, devId));

  printf("name              : %s\n", prop.name);
  printf("compute capability: %d.%d\n", prop.major, prop.minor);
  printf("SMs               : %d\n", prop.multiProcessorCount);
  printf("maxThreadsPerBlock: %d\n", prop.maxThreadsPerBlock);
  printf("maxThreadsPerSM   : %d\n", prop.maxThreadsPerMultiProcessor);
  printf("maxBlocksPerSM    : %d\n", prop.maxBlocksPerMultiProcessor);
  printf("warpSize          : %d\n", prop.warpSize);
  printf("regsPerSM         : %d\n", prop.regsPerMultiprocessor);
  printf("sharedMemPerSM    : %zu\n", prop.sharedMemPerMultiprocessor);
  printf("sharedMemPerBlock : %zu\n", prop.sharedMemPerBlock);
  printf("globalMem         : %.2f GB\n", prop.totalGlobalMem / 1e9);
  printf("memoryClockRate   : %.2f GHz\n", prop.memoryClockRate / 1e6);
  printf("memoryBusWidth    : %d bit\n", prop.memoryBusWidth);
  // TODO: 自己算出理论带宽 = 2 * clock * busWidth / 8，与 prop 对比
  return 0;
}
```

**硬件档案（T4 填写后留作全课程基准）**：

| 字段 | 值 | 用途 |
|---|---|---|
| SM 数 | 40 | 算 occupancy |
| 每 SM 最大线程 | 1536 | 算同时驻留线程 |
| 每 block 最大线程 | 1024 | block 上限 |
| 每 SM 最多驻留 block | 16 | 小 block 时 occupancy 反而被它卡住（题4.8） |
| warpSize | 32 | 分析合并访存/分化 |
| 每 SM 寄存器 | 65536 | 算寄存器限制下的 occupancy |
| 每 SM shared memory | 64 KB | 分块大小时的上限 |
| 理论带宽 | 320 GB/s | 所有带宽题的满分线 |

**验收**：
- 程序输出与上表一致
- 能回答："我启动 10 万个线程，同时真正在跑的有多少？"（40 SM × 1536 = 61440 → 剩下的排队）
- 能用 `memoryClockRate × memoryBusWidth` 手算出 320 GB/s

**面试考点**：能背出自己用过的卡的这几个数字，是"真跑过"和"只读过文档"的分水岭。

---

## 题3.5 组织线程模型

**章节 3.5** ｜ 文件 `ch3/p35_gridstride.cu`

**知识点**：grid-stride loop；block 大小对性能的影响；为什么 PyTorch 的 elementwise kernel 都这么写。

**题目**：三个实验。

**实验 A：grid-stride 正确性**

```cpp
/// @brief SAXPY with grid-stride：线程数固定，数据量任意
__global__ void saxpy(float a, const float* x, float* y, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x) {
    // TODO: y[i] = a * x[i] + y[i];
  }
}
// 用 n = 1<<27（1.34 亿），只开 1024 个 block × 256 线程 = 26 万线程
```

**实验 B：block 大小扫描**

固定总线程数，扫描 `block ∈ {32, 64, 128, 256, 512, 1024}`，记录耗时：

| block | 耗时 (ms) | 备注 |
|---|---|---|
| 32 |  | 刚好 1 个 warp |
| 64 |  | |
| 128 |  | |
| 256 |  | 常用默认 |
| 512 |  | |
| 1024 |  | 单 block 上限 |

**实验 C：block 数量的影响**

固定 block=256，扫 `grid ∈ {SM数, SM数×4, SM数×8, SM数×32}`，观察耗时曲线。**目标是让 grid 数 = SM 数 × 每 SM 可驻留 block 数（整数倍驻留，不留尾块）**。

**验收**：
- 实验 A 对拍通过，n=1.34 亿不崩
- 实验 B 找到耗时最低的 block 值，并解释为什么 256 附近的平坦区是这个形状
- 实验 C 能说出"grid 太少 → SM 空转；grid 太多 → 调度开销"，找到拐点

**面试考点**：
- grid-stride 的两个收益：线程数与数据量解耦（能处理任意大的输入）+ block 数可控（减少调度开销）
- 「elementwise kernel 的 block 为什么常取 256」——因为它能在大多数 SM 上取到较好的 occupancy，同时不给寄存器/共享内存造成压力

---

## 第3章复盘（周末填写）

写一份"CUDA 程序骨架"备忘单，包含：

1. 一个最小可用的 `main()` 骨架（分配 → 上行 → 启动 → 检查 → 下行 → 对拍 → 释放），能闭卷默写
2. 两个宏：`CHECK_SYNC` 和 `CHECK_LAUNCH`，能说出各自用在什么位置
3. 一张三段计时表（H2D / kernel / D2H 的耗时与带宽），并写一句结论
4. 一个数字：你测出的最优 block 大小与对应耗时
