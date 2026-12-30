# 第2章 · CUDA 编程基础（题2.1–2.6）

> 对应课程 2.1–2.6。目标：搞清「核函数是什么、线程怎么编号、nvcc 怎么把代码变成 GPU 指令、为什么会有兼容性问题」。
> 全程在 Kaggle T4 上做，编译参数统一 `-arch=sm_75`。

---

## 题2.1 从 C++ 编程到 CUDA 编程

**章节 2.1** ｜ 文件 `ch2/p21_first_kernel.cu`

**知识点**：host / device 代码分离、`__global__`、`<<<>>>` 启动配置、`cudaMemcpy` 两个方向。

**题目**：先用纯 C++ 写 `c[i] = a[i] + b[i]`（n = 1<<24），跑一遍拿到 CPU 耗时；再改写成 CUDA 版本，跑出 GPU 耗时并对比。

**CPU 版先行**（理解"要搬哪些数据"）：

```cpp
/// @brief CPU 版向量加法：作为对照基线
void vecAddCpu(const float* a, const float* b, float* c, int n) {
  for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];
}
```

**CUDA 版模板**：

```cpp
#include "utils.cuh"

/// @brief GPU 版向量加法：每线程负责一个元素
/// @param a,b 输入向量  @param c 输出向量  @param n 元素个数
__global__ void vecAddGpu(const float* a, const float* b, float* c, int n) {
  // TODO: 计算全局线程索引 i = blockIdx.x * blockDim.x + threadIdx.x
  // TODO: if (i < n) c[i] = a[i] + b[i];
}

int main() {
  const int n = 1 << 24;
  const size_t bytes = n * sizeof(float);
  float *h_a = (float*)malloc(bytes), *h_b = (float*)malloc(bytes);
  float *h_c = (float*)malloc(bytes), *h_ref = (float*)malloc(bytes);
  for (int i = 0; i < n; ++i) { h_a[i] = 1.0f; h_b[i] = 2.0f; }

  float *d_a, *d_b, *d_c;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));
  CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

  const int block = 256;
  const int grid = (n + block - 1) / block;
  // TODO: 用 time_ms 包住 kernel 启动，打印毫秒
  //       vecAddGpu<<<grid, block>>>(d_a, d_b, d_c, n);
  // TODO: cudaMemcpy 把 d_c 拷回 h_c（方向 DeviceToHost）

  vecAddCpu(h_a, h_b, h_ref, n);
  int bad = 0;
  for (int i = 0; i < n; ++i)
    if (fabsf(h_c[i] - h_ref[i]) > 1e-5f) ++bad;
  printf("%s bad=%d\n", bad == 0 ? "PASS" : "FAIL", bad);

  CUDA_CHECK(cudaFree(d_a));  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  free(h_a); free(h_b); free(h_c); free(h_ref);
  return 0;
}
```

**验收**：
- 输出 PASS
- 报出 CPU 与 GPU 各自耗时，能解释为什么这个规模下加速比不算夸张（含拷贝开销）
- 能画出数据流：host → device → kernel → device → host

**常见错误**：忘了 `cudaMemcpy` 就直接读 `h_c`（读到未初始化内存，永远 FAIL）。

**面试考点**：CUDA 不是新语言，是 C++ 的**扩展**——同一份文件里 host 代码和 device 代码共存，`nvcc` 负责拆分编译。

---

## 题2.2 核函数

**章节 2.2** ｜ 文件 `ch2/p22_kernel_rules.cu`

**知识点**：`__global__` / `__device__` / `__host__` 三者的分工与调用规则。

**四条硬规则**（先背下来，再用代码去撞）：

1. `__global__` 只能返回 `void`
2. `__global__` 不能是类的成员函数（不能是虚函数）
3. `__global__` 不能用可变参数、不能递归
4. `__device__` 函数只能被 device 代码调用；`__global__` 只能被 host 调用（或用动态并行时被 device 调用）

**题目**：写三组对比实验。

```cpp
/// @brief 设备端函数：只能被 kernel 或其他设备函数调用
__device__ float square(float x) { return x * x; }

/// @brief 正常 kernel：调用 __device__ 函数
__global__ void useDeviceFunc(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = square(in[i]);
}

// --- 实验A：让 kernel 返回值（去掉注释，观察编译报错原文）---
// __global__ int badReturn() { return 1; }

// --- 实验B：让 kernel 递归调用自己（观察报错）---
// __global__ void badRecursion(int n) { if (n > 0) badRecursion(n - 1); }

// --- 实验C：host 代码直接调用 __device__ 函数（观察报错）---
// 在 main 里写: square(2.0f);

int main() {
  // TODO: 正常跑通 useDeviceFunc，对拍 square 的结果
  // TODO: 依次去掉 A/B/C 的注释，把三条报错原文抄到下面的记录表
  return 0;
}
```

**验收**：三条报错原文都亲手撞出来，并抄进表里：

| 实验 | 报错关键字 | 违反的规则 |
|---|---|---|
| A 返回值 |  |  |
| B 递归 |  |  |
| C host 调 device |  |  |

**面试考点**：为什么 kernel 不能有返回值？（成千上万线程各返回一个值，返回值给谁？所以只能写内存。）

---

## 题2.3 线程模型

**章节 2.3** ｜ 文件 `ch2/p23_thread_model.cu`

**知识点**：thread → warp → block → grid 四层结构；`threadIdx` / `blockIdx` / `blockDim` / `gridDim` 四个内建变量。

**题目**：启动 `<<<3, 8>>>`，让每个线程打印自己的四元组，并用"哪个线程属于哪个 warp"来验证 warp 是按 `threadIdx.x` 每 32 个一组的。

```cpp
/// @brief 打印线程坐标：验证 4 层结构
__global__ void printIds() {
  int tid = threadIdx.x;
  // TODO: 打印 blockIdx.x, blockDim.x, gridDim.x, tid, 以及 tid / 32 得到的 warp 编号
  //       格式建议: "block %d | warp %d | lane %d"
}

int main() {
  // TODO: printIds<<<3, 8>>>(); 然后 cudaDeviceSynchronize();
  // TODO: 再启动 printIds<<<2, 64>>>(); 观察 warp 编号 0 和 1 的分界
  return 0;
}
```

**必须能画出来的图**（手画在纸上，拍照存档）：

```
grid (gridDim.x = 3)
 ├── block 0 (blockDim.x = 8) → thread 0..7   → 全部属于 warp 0（因为不满 32，硬件按 1 个 warp 发射）
 ├── block 1
 └── block 2
```

**验收**：
- 输出顺序**不是** 0,1,2,3...（block 之间并发，顺序随机）——能解释为什么
- 用 `<<<2, 64>>>` 时，tid 0–31 是 warp 0，32–63 是 warp 1
- 能说清：**block 之间没有执行顺序保证，block 内所有线程也不保证同进同退，只有 warp 内是锁步的**

**面试考点**：block 是资源分配单位（一个 block 只能在一个 SM 上），warp 是**调度和执行**单位。这两个概念混了，后面 occupancy 和分化就全乱。

---

## 题2.4 线程全局索引计算方式

**章节 2.4** ｜ 文件 `ch2/p24_index.cu`

**知识点**：一维/二维/三维索引的推导；行主序（row-major）下标展开。

**题目**：分三步。

**Step 1**：手推二维索引，不准查资料。

```cpp
/// @brief 二维网格：每个线程算一个 (row, col) 上的元素
/// @note  矩阵按行主序存储：idx = row * width + col
__global__ void kernel2D(float* data, int width, int height) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;   // 列：x 方向
  int row = blockIdx.y * blockDim.y + threadIdx.y;   // 行：y 方向
  if (col < width && row < height) {
    int idx = row * width + col;
    // TODO: data[idx] = row * 1000 + col; 便于回读验证
  }
}

// 启动配置
dim3 block(16, 16);
dim3 grid((width + 15) / 16, (height + 15) / 16);
```

**Step 2**：反向练习——给出 `block(32,8)`、`grid(4,2)`，**手算**出
`blockIdx=(2,1)`、`threadIdx=(5,3)` 对应的 `(col,row)` 和线性下标（设 width=150）。写完再用 `printf` 验证。

> **自检答案**（先自己算完再看）：col = 2×32+5 = **69**；row = 1×8+3 = **11**；idx = 11×150+69 = **1719**。

**Step 3**：三维索引（给点云用，n×3 个 float）：

```cpp
/// @brief 三维网格：每个线程处理一个点的 x/y/z 分量
__global__ void kernel3D(float* pts, int numPoints) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;   // j ∈ [0,3) 表示分量
  if (i < numPoints && j < 3) {
    // TODO: 每个点写 pts[i*3+j] = i; 便于验证
  }
}
```

**验收**：
- Step 2 的手算结果与程序输出一致
- 能解释为什么 `blockDim.x` 一般取 32 的倍数（warp 对齐，避免最后一块浪费）
- 能说出 `(width + 15) / 16` 是向上取整，除不尽时的越界线程靠 `if` 挡住

**面试考点**：面试常直接问"给你一个 1080p 图像、block 是 16×16，grid 怎么算"。这题就是标准答案模板。

---

## 题2.5 nvcc 编译流程与 GPU 计算能力

**章节 2.5** ｜ 文件 `ch2/p25_nvcc.cu`

**知识点**：`-arch=sm_75` 的含义；PTX（虚拟 ISA）与 SASS（真实机器码）的关系；计算能力决定了哪些指令可用。

**题目**：一份源码，四种编译方式，逐一看产物差异。

```python
# Kaggle 里依次执行，观察文件大小和内容
%%writefile /content/drive/MyDrive/cuda_learning/ch2/p25_nvcc.cu
#include "utils.cuh"
__global__ void add(float* c) { int i = threadIdx.x; c[i] = c[i] + 1.0f; }
int main() { return 0; }
```

```bash
# ① 只生成 PTX（虚拟 ISA，跨架构通用）
nvcc -arch=compute_75 -ptx p25_nvcc.cu -o p25.ptx
# ② 只生成 SASS 的 cubin（Turing 真实机器码）
nvcc -arch=sm_75 -cubin p25_nvcc.cu -o p25.cubin
cuobjdump -sass p25.cubin | head -40
# ③ 传统分步：先 -ptx 再 ptxas
nvcc -arch=compute_75 -ptx p25_nvcc.cu -o p25b.ptx
ptxas -arch=sm_75 p25b.ptx -o p25b.cubin
# ④ 看 ptxas 优化详情（寄存器/溢出/occupancy 理论值）
nvcc -arch=sm_75 --ptxas-options=-v p25_nvcc.cu -o p25 2>&1
```

**要回答的四个问题**（写进文档）：

1. `.ptx` 和 `.cubin` 有什么本质区别？（提示：一个是虚拟 ISA 可以被 JIT，一个是真实机器码）
2. 同一个 kernel，`-arch=compute_75` 和 `-arch=sm_75` 产出的东西差在哪？
3. T4 是 `sm_75`，RTX 4090 是 `sm_89`，Jetson Orin 是 `sm_87`——如果编译时写 `-arch=sm_75` 拿到 Orin 上跑，会怎样？
4. `--ptxas-options=-v` 里 `Used N registers` 和 occupancy 有什么关系？

**验收**：
- 四种产物都生成成功，`p25.ptx` 和 `cuobjdump` 的 SASS 都贴进笔记
- 能画出 nvcc 的两条路径：`cu → (cudafe) → .cpp/.gpu → (cicc) → PTX → (ptxas) → cubin/SASS`

**这题不需要跑 kernel**：`nvcc -ptx` / `cuobjdump -sass` 都是纯编译期操作，Kaggle 里照样能出结果——重点是把产物读明白。

**面试考点**：PTX 是"CUDA 的字节码"，cubin 是"某个架构的机器码"；这就是为什么 NVIDIA 能跨代兼容——老 PTX 可以在新卡上 JIT。

---

## 题2.6 CUDA 程序兼容性问题

**章节 2.6** ｜ 文件 `ch2/p26_compat.cu`

**知识点**：`__CUDA_ARCH__` 宏、架构不匹配的运行时错误、向后/向前兼容的边界。

**题目**：三个实验。

**实验 A：用错架构编译并在 T4 上跑**

T4 是 `sm_75`（major = 7）。先记住两条完全不同的规则：

- **cubin（SASS 机器码）**：能在 **GPU major ≥ cubin major** 的 GPU 上运行（**向后兼容**，新硬件跑旧机器码）；反过来 GPU major < cubin major → `no kernel image`。
- **PTX（虚拟 ISA）**：架构无关，只要 GPU 的 major ≥ PTX 编译时的 major，就能被驱动 **JIT** 成当前 GPU 的机器码。

而 `-arch=sm_XX` **只嵌入该架构的 cubin**，`-arch=compute_XX` **才嵌入 PTX**（`-arch=sm_XX` 等价于 `-gencode arch=compute_XX,code=sm_XX`，fatbin 里没有 PTX）。

⚠️ 注意：CUDA 13.0 已移除 sm_70 及更老架构的编译支持（`nvcc` 直接报 `Unsupported gpu architecture`）。所以下面用 sm_75 作为"原生"，并把"旧架构"限定在仍受支持的范围内做对照——真正的降级对照只能用 `-arch=sm_70` + CUDA 12.x 旧工具链，本课不要求。

```bash
# ① 只嵌 PTX（compute_75 的 PTX）→ 同架构直接选用，无需 JIT
nvcc -arch=compute_75 p26_compat.cu -o p75ptx && ./p75ptx   # 预期：能跑
# ② 嵌 sm_70 cubin（major 7 ≤ 7 → 向后兼容，Turing 能跑 Pascal 的机器码）
nvcc -arch=sm_70 p26_compat.cu -o p70 && ./p70             # 预期：能跑（旧架构机器码）
# ③ 嵌 sm_89 cubin（major 8 > 7 → T4 不支持）→ 跑不了
nvcc -arch=sm_89 p26_compat.cu -o p89 && ./p89             # 预期：no kernel image is available
# ④ 正对照组：恰好 sm_75
nvcc -arch=sm_75 p26_compat.cu -o p75 && ./p75             # 预期：能跑（完美匹配）
```

> **核心区分点**：②和④都能跑，但 `cuobjdump -sass` 出来的指令不一样——②是 Pascal 的指令序列，④是 Turing 的。这就是"向后兼容"的物理实现。
>
> ①和②的区别看产物：`cuobjdump -ptx ./p75ptx` 能看到 PTX，`cuobjdump -ptx ./p70` 看不到——cubin 里没有 PTX。

**实验 B：用宏判断当前编译的架构**

```cpp
/// @brief 打印编译期架构号，验证 __CUDA_ARCH__ 只在 device 侧有效
__global__ void showArch() {
#ifdef __CUDA_ARCH__
  printf("device code compiled for sm_%d\n", __CUDA_ARCH__ / 10);
#else
  printf("this line never runs on device\n");
#endif
}
```

**实验 C：故意不检查返回值的代价**

```cpp
// 申请超过显存的量（T4 是 16GB）
float* p = nullptr;
cudaMalloc(&p, 100ULL * 1024 * 1024 * 1024);   // 100GB，必然失败
// TODO: 不检查返回值，紧接着用 p 做一次 cudaMemset，看会发生什么
// TODO: 然后改成 CUDA_CHECK(cudaMalloc(...)) 再跑一次，对比两种表现
```

**验收**：
- 三组实验现象都记录下来，能解释 `no kernel image is available for execution on the device` 这句报错的含义
- 能说清两条兼容路径：**cubin 能在任何 major ≥ cubin major 的 GPU 上运行（向后兼容，新硬件跑旧机器码）**；**PTX 能被驱动 JIT 到当前 GPU 的机器码**。反过来，major < cubin major → 报 `no kernel image`
- 实验 C 能说明为什么**每个 CUDA 调用都要检查返回值**——这就是下一章 3.2 的动机

**面试考点**：跨机器部署时"编译架构没对上"是最常见的线上事故之一，讲得出来说明真部署过。

---

## 第2章复盘（周末填写）

1. 一张图：thread → warp → block → grid，标注哪个是"资源分配单位"、哪个是"调度单位"
2. 一条命令：能默写出"把 .cu 编成 sm_75 可执行并打印寄存器用量"的完整 nvcc 命令
3. 一句话：为什么 kernel 必须是 `void` 返回值？
4. 一个坑：写下本章你踩过的最花时间的一个错误
