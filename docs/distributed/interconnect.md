# 硬件互联与卡间通信

多卡并行的性能上限往往由「卡与卡之间怎么连」决定。写推理引擎之前，先弄清楚机器的互联拓扑与测量方法。

## 硬件互联的三个维度

| 维度 | 取值 | 影响 |
| :--- | :--- | :--- |
| 卡数 | 1 / 2 / 4 / 8 / 多机 | 决定可用的并行策略与切分方式 |
| 异构性 | 同构 / 异构 GPU | 异构卡之间需按最慢卡对齐，带宽与算力不同 |
| 互联方式 | PCIe / NVLink / NVSwitch | 决定集合通信的延迟与带宽，尤其影响 TP |

## 常见互联方式

| 方式 | 特点 | 适用 |
| :--- | :--- | :--- |
| PCIe | 通用、便宜；带宽受代际与 lane 数限制 | TP 之外的并行、数据加载、跨机通信 |
| NVLink | GPU 间点对点高速互联，带宽远高于 PCIe | 单机 TP / EP 的核心通道 |
| NVSwitch | 多卡全互联交换芯片，避免拓扑非对称 | 8 卡 NVLink 全互联服务器 |
| P2P | 通过 PCIe 直接访问另一张卡的显存（需支持且开启） | 检查互联能力与小消息传递 |
| CXL | 面向内存扩展与池化的互联协议 | 后续内存池化方向，当前推理场景较少 |

## 单机状态完整分类

判断一台机器属于哪类，决定了 TP 能做到多高的效率：

1. **单卡**：无卡间通信；
2. **NVLink 多卡**：卡间高速对称互联，适合 TP / EP；
3. **PCIe 同构多卡**：所有卡规格相同，但跨 PCIe 通信，TP 受带宽限制；
4. **PCIe 异构多卡**：卡的型号/显存/带宽不同，需要按瓶颈卡规划；
5. **跨 NUMA 多卡**：CPU 插槽与 PCIe 根复合体不同，跨 NUMA 访问延迟更高。

::: tip 实践原则
在写多卡代码前，先用 `nvidia-smi topo -m` 看拓扑矩阵与 `nvidia-smi nvlink -s` 看 NVLink 状态；不要假设「插在一台机器上就是 NVLink 互联」。
:::

## 常用测量命令

```bash
# 1. 查看 GPU 与驱动
nvidia-smi
nvidia-smi -q

# 2. 拓扑矩阵（PHB / PIX / NVLink 等连接类型）
nvidia-smi topo -m

# 3. NVLink 状态与带宽
nvidia-smi nvlink -s

# 4. 查询 P2P 能力
nvidia-smi topo --p2p-matrix

# 5. 带宽测试（若有 nccl-tests）
./build/all_reduce_perf -b 8M -e 128M -g 8
```

## 通信测量方法与口径

- **小消息延迟**：消息很小时带宽测不准，关注「延迟随消息大小」曲线；
- **大消息带宽**：关注总线带宽（bus bandwidth）是否接近理论互联带宽；
- **All-Reduce 实测**：用 nccl-tests 跑 `all_reduce_perf`，记录不同消息大小下的 algbw / busbw；
- **新机快速验证流程**：
  1. `nvidia-smi topo -m` 确认拓扑；
  2. 检查 `nvlink -s` 或 `nvidia-smi -q` 是否降速（PCIe 协商宽度、NVLink 链路数）；
  3. 跑一次 NCCL all-reduce，确认通信库与硬件都正常；
  4. 再跑推理/训练任务，避免把通信库问题误判为模型问题。

## 与并行策略的关系

| 并行 | 对互联的敏感度 | 原因 |
| :--- | :--- | :--- |
| TP | 最高 | 几乎每层都有 all-reduce，延迟直接叠加在每步 decode 上 |
| EP | 高 | 每个 MoE 层的 token 需要 all-to-all 分发与回收 |
| PP | 中 | 只在 stage 边界传递隐藏状态，通信量较小 |
| DP | 低 | 推理副本之间无需参数同步 |
