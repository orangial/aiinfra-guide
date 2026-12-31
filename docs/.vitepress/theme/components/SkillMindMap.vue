<script setup lang="ts">
import { ref } from 'vue'

interface Group {
  name: string
  count: string
  items: string[]
}

interface Branch {
  id: string
  index: string
  title: string
  count: string
  color: string
  link: string
  note: string
  groups: Group[]
}

const branches: Branch[] = [
  {
    id: 'basics',
    index: '01',
    title: '基础入门',
    count: '14 节',
    color: '#3b82f6',
    link: '/cuda/01-cuda-basics',
    note: '打通 PyTorch / Triton / CUDA 三套编程模型',
    groups: [
      {
        name: '三套编程模型',
        count: '3',
        items: [
          'PyTorch · Triton · CUDA C++ 对照',
          '线程层级：Grid → Block → Warp → Thread',
          '内存层级：Global · Shared · Register'
        ]
      },
      {
        name: '逐元素算子',
        count: '3',
        items: [
          '每线程独立处理，零线程通信，典型 Memory-Bound',
          '向量化访存：float4 / half2 合并读写',
          '核心目标：把显存带宽吃满'
        ]
      },
      {
        name: '典型算子 8 连',
        count: '8',
        items: [
          'Add · Mul · ReLU · SiLU · GeLU',
          'LeakyReLU · Clamp · Residual Add'
        ]
      }
    ]
  },
  {
    id: 'reduction',
    index: '02',
    title: '归约与扫描',
    count: '11 节',
    color: '#8b5cf6',
    link: '/cuda/mini-cuda-ops',
    note: '线程协作把一段数据压成一个值或前缀结果',
    groups: [
      {
        name: '归约 Reduction',
        count: '5',
        items: [
          'Sum · Max · Mean：整段数据压成一个值',
          'Warp Shuffle：__shfl_down_sync 无 SMEM Warp 内归约',
          '跨 Warp：小块 Shared Memory + 减少 __syncthreads()'
        ]
      },
      {
        name: '扫描 Scan',
        count: '3',
        items: ['Prefix Sum / cumsum', '流压缩、基数排序等并行算法的地基']
      },
      {
        name: '统计类归一化',
        count: '3',
        items: [
          'Softmax · LayerNorm · RMSNorm',
          'Fused Residual + RMSNorm：省一次 HBM 读写往返',
          '直接落进 vllm-v3 单卡算子优化'
        ]
      }
    ]
  },
  {
    id: 'memory',
    index: '03',
    title: '访存与工具',
    count: '8 节',
    color: '#10b981',
    link: '/cuda/03-hardware-memory',
    note: '解决「算得快但搬得慢」的 Memory-Bound 问题',
    groups: [
      {
        name: '性能分析三级放大镜',
        count: '3',
        items: [
          'torch.profiler：PyTorch 算子级',
          'Nsight Systems：系统时间线与 Bubble',
          'Nsight Compute：单 Kernel 显微镜与 Roofline'
        ]
      },
      {
        name: '访存受限模式',
        count: '5',
        items: [
          '合并访存 Coalesced Memory Access',
          'Shared Memory Bank Conflict 消除',
          '数据对齐与向量化',
          '矩阵转置 Transpose 优化',
          '算子融合 Kernel Fusion'
        ]
      }
    ]
  },
  {
    id: 'gemm',
    index: '04',
    title: '矩阵与卷积',
    count: '10 节',
    color: '#f59e0b',
    link: '/cuda/mini-cuda-ops',
    note: '深度学习算力核心：大矩阵下属于 Compute-Bound',
    groups: [
      {
        name: '通用矩阵乘 GEMM',
        count: '3',
        items: [
          '朴素版 → Shared Memory Tiling',
          'Register Tiling 二维寄存器分块',
          'Double Buffering 隐藏访存延迟',
          'Tensor Core：WMMA / MMA / WGMMA'
        ]
      },
      {
        name: '量化与低秩',
        count: '3',
        items: [
          'FP16 / BF16 · FP8 · INT8 / INT4',
          'W4A16 · SmoothQuant · AWQ 反量化融合',
          '以计算换带宽，救治小 Batch Decode'
        ]
      },
      {
        name: '卷积 Conv2d',
        count: '2',
        items: ['im2col + GEMM 视角的卷积实现']
      },
      {
        name: '频域方法',
        count: '2',
        items: ['FFT 等频域算子']
      }
    ]
  },
  {
    id: 'attention',
    index: '05',
    title: '注意力机制',
    count: '10 节',
    color: '#ec4899',
    link: '/inference/vllm/v1',
    note: 'LLM 推理最核心的算子战场',
    groups: [
      {
        name: '基础注意力',
        count: '3',
        items: [
          '标准 QKV → QK^T → Softmax → V',
          '显存与带宽随序列长度平方增长'
        ]
      },
      {
        name: '高效变体',
        count: '3',
        items: [
          'GQA · MQA · Sliding Window',
          'FlashAttention：Online Softmax 分块，中间结果留在 SRAM',
          '避免注意力矩阵落盘 HBM'
        ]
      },
      {
        name: '位置编码与融合',
        count: '2',
        items: [
          'RoPE 旋转位置编码',
          'RoPE / RMSNorm 融合（对应 vllm-v0）'
        ]
      },
      {
        name: '高阶优化',
        count: '2',
        items: [
          'PagedAttention：非连续物理 KV Block 间接寻址（vllm-v1）',
          'FlashDecoding：沿 KV 序列长度切分并行'
        ]
      }
    ]
  },
  {
    id: 'parallel',
    index: '06',
    title: '并行与算法',
    count: '7 节',
    color: '#06b6d4',
    link: '/cuda/kernel-samples',
    note: '非规则并行：负载均衡与数据依赖处理',
    groups: [
      {
        name: '稀疏计算',
        count: '2',
        items: [
          'Top-K · Sparse Matrix',
          'MoE Router 分发与专家负载均衡'
        ]
      },
      {
        name: '排序与搜索',
        count: '3',
        items: [
          'Bitonic Sort · Radix Sort',
          'Top-K / Top-P Sampling（推理采样阶段）'
        ]
      },
      {
        name: '迭代与聚类',
        count: '2',
        items: ['并行 K-Means · 图算法', '锻炼负载均衡与不规则数据依赖处理']
      }
    ]
  },
  {
    id: 'frontier',
    index: '07',
    title: '前沿算子',
    count: '2+ 方向',
    color: '#f97316',
    link: '/guide/roadmap',
    note: '软硬件协同与新架构的前沿方向',
    groups: [
      {
        name: '图形学交叉',
        count: '1',
        items: ['3DGS Rasterization：3D 高斯溅射光栅化']
      },
      {
        name: 'LLM 最前沿',
        count: '2+',
        items: [
          'FlashAttention-3：TMA · 异步流水线 · FP8（Hopper）',
          'MLA：Multi-head Latent Attention（DeepSeek）'
        ]
      }
    ]
  }
]

const collapsed = ref<Record<string, boolean>>({})

function isCollapsed(id: string): boolean {
  return !!collapsed.value[id]
}

function toggle(id: string): void {
  collapsed.value = { ...collapsed.value, [id]: !collapsed.value[id] }
}

function expandAll(): void {
  collapsed.value = {}
}

function collapseAllBranches(): void {
  const next: Record<string, boolean> = {}
  for (const branch of branches) next[branch.id] = true
  collapsed.value = next
}

function trunkOnly(): void {
  const next: Record<string, boolean> = {}
  for (const branch of branches) {
    branch.groups.forEach((_, index) => {
      next[`${branch.id}-g${index}`] = true
    })
  }
  collapsed.value = next
}
</script>

<template>
  <section class="mindmap-section">
    <div class="section-head">
      <h2>算子学习路线 · 思维导图</h2>
      <p>
        7 大方向 · 60+ 练习。点击任意节点即可「剪枝」隐藏其子分支，再次点击展开；也可以一键只看主干。
      </p>
    </div>

    <div class="mindmap-toolbar">
      <button type="button" class="tool-btn" @click="expandAll">展开全部</button>
      <button type="button" class="tool-btn" @click="trunkOnly">仅看主干</button>
      <button type="button" class="tool-btn" @click="collapseAllBranches">折叠全部分支</button>
      <span class="tool-hint">点击带 ▾ 的节点可单独剪枝该局部</span>
    </div>

    <div class="mindmap-canvas">
      <div class="map-root">
        <span class="map-root-kicker">GPU KERNEL ROADMAP</span>
        <h3>CUDA / Triton 算子练习地图</h3>
        <p>基础入门 → 归约扫描 → 访存优化 → 矩阵卷积 → 注意力 → 并行算法 → 前沿算子</p>
      </div>

      <div class="map-trunk" aria-hidden="true"></div>

      <div class="branch-grid">
        <article
          v-for="branch in branches"
          :key="branch.id"
          class="branch-card"
          :class="{ 'is-collapsed': isCollapsed(branch.id) }"
          :style="{ '--branch-accent': branch.color }"
        >
          <div class="branch-head-wrap">
            <button
              type="button"
              class="branch-head"
              :aria-expanded="!isCollapsed(branch.id)"
              @click="toggle(branch.id)"
            >
              <span class="branch-index">{{ branch.index }}</span>
              <span class="branch-title">{{ branch.title }}</span>
              <span class="branch-count">{{ branch.count }}</span>
              <span class="chevron" :class="{ rotated: isCollapsed(branch.id) }">▾</span>
            </button>
            <a class="branch-link" :href="branch.link" @click.stop>笔记 ↗</a>
          </div>

          <p class="branch-note">{{ branch.note }}</p>

          <div v-show="!isCollapsed(branch.id)" class="branch-body">
            <div v-for="(group, gi) in branch.groups" :key="group.name" class="group">
              <button
                type="button"
                class="group-head"
                :aria-expanded="!isCollapsed(`${branch.id}-g${gi}`)"
                @click="toggle(`${branch.id}-g${gi}`)"
              >
                <span class="group-dot"></span>
                <span class="group-name">{{ group.name }}</span>
                <span class="group-count">{{ group.count }}</span>
                <span v-if="isCollapsed(`${branch.id}-g${gi}`)" class="hidden-badge">
                  +{{ group.items.length }}
                </span>
                <span
                  class="chevron small"
                  :class="{ rotated: isCollapsed(`${branch.id}-g${gi}`) }"
                >▾</span>
              </button>
              <ul v-show="!isCollapsed(`${branch.id}-g${gi}`)" class="leaf-list">
                <li v-for="item in group.items" :key="item">{{ item }}</li>
              </ul>
            </div>
          </div>

          <div v-if="isCollapsed(branch.id)" class="collapsed-summary">
            已剪枝 · {{ branch.groups.length }} 组 / {{ branch.count }}（点击展开）
          </div>
        </article>
      </div>
    </div>
  </section>
</template>

<style scoped>
.mindmap-section {
  margin-top: 52px;
}

.section-head {
  margin-bottom: 18px;
}

.section-head h2 {
  font-size: 24px;
  font-weight: 700;
  letter-spacing: -0.02em;
  border-top: none;
  margin: 0 0 8px;
  padding: 0;
  color: var(--vp-c-text-1);
}

.section-head p {
  margin: 0;
  color: var(--vp-c-text-2);
  font-size: 15px;
  line-height: 1.7;
}

.mindmap-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 14px;
}

.tool-btn {
  appearance: none;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-1);
  padding: 6px 14px;
  border-radius: 999px;
  font-size: 13px;
  cursor: pointer;
  transition: border-color 0.2s ease, color 0.2s ease, background 0.2s ease;
}

.tool-btn:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
}

.tool-hint {
  font-size: 12px;
  color: var(--vp-c-text-3);
  margin-left: 4px;
}

.mindmap-canvas {
  position: relative;
  padding: 26px 22px 24px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 18px;
  background:
    radial-gradient(circle at 50% 0%, rgba(59, 130, 246, 0.1), transparent 45%),
    var(--vp-c-bg-soft);
  overflow: hidden;
}

.map-root {
  position: relative;
  z-index: 1;
  max-width: 640px;
  margin: 0 auto;
  padding: 18px 22px;
  text-align: center;
  border: 1px solid var(--vp-c-brand-1);
  border-radius: 14px;
  background: var(--vp-c-bg);
  box-shadow: 0 10px 28px rgba(37, 99, 235, 0.12);
}

.map-root-kicker {
  display: inline-block;
  font-family: var(--vp-font-family-mono);
  font-size: 11px;
  letter-spacing: 0.12em;
  color: var(--vp-c-brand-1);
  margin-bottom: 6px;
}

.map-root h3 {
  margin: 0 0 6px;
  font-size: 19px;
  font-weight: 700;
  color: var(--vp-c-text-1);
}

.map-root p {
  margin: 0;
  font-size: 13px;
  line-height: 1.6;
  color: var(--vp-c-text-3);
}

.map-trunk {
  width: 2px;
  height: 24px;
  margin: 0 auto;
  background: linear-gradient(180deg, var(--vp-c-brand-1), transparent);
}

.branch-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
  gap: 14px;
  align-items: start;
}

.branch-card {
  position: relative;
  border: 1px solid var(--vp-c-divider);
  border-radius: 14px;
  background: var(--vp-c-bg);
  padding: 14px 16px 16px;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.branch-card::before {
  content: '';
  position: absolute;
  left: 0;
  top: 16px;
  bottom: 16px;
  width: 3px;
  border-radius: 3px;
  background: var(--branch-accent);
  opacity: 0.85;
}

.branch-card:hover {
  border-color: var(--branch-accent);
  box-shadow: 0 8px 22px rgba(15, 23, 42, 0.08);
}

.branch-card.is-collapsed {
  padding-bottom: 14px;
}

.branch-head-wrap {
  display: flex;
  align-items: center;
  gap: 8px;
  padding-left: 6px;
}

.branch-head {
  flex: 1;
  display: flex;
  align-items: center;
  gap: 8px;
  appearance: none;
  border: none;
  background: transparent;
  padding: 2px 0;
  cursor: pointer;
  text-align: left;
  color: var(--vp-c-text-1);
}

.branch-index {
  font-family: var(--vp-font-family-mono);
  font-size: 11px;
  font-weight: 600;
  color: var(--branch-accent);
  padding: 2px 6px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--branch-accent) 14%, transparent);
}

.branch-title {
  font-size: 15px;
  font-weight: 700;
  color: var(--vp-c-text-1);
}

.branch-count {
  font-size: 11px;
  color: var(--vp-c-text-3);
  margin-left: auto;
  white-space: nowrap;
}

.branch-link {
  font-size: 12px;
  color: var(--vp-c-text-3);
  text-decoration: none !important;
  white-space: nowrap;
  transition: color 0.2s ease;
}

.branch-link:hover {
  color: var(--vp-c-brand-1);
}

.chevron {
  display: inline-block;
  font-size: 12px;
  color: var(--vp-c-text-3);
  transition: transform 0.2s ease;
  line-height: 1;
}

.chevron.rotated {
  transform: rotate(-90deg);
}

.chevron.small {
  font-size: 10px;
}

.branch-note {
  margin: 6px 0 0 6px;
  font-size: 12px;
  line-height: 1.6;
  color: var(--vp-c-text-3);
}

.branch-body {
  margin-top: 10px;
  padding-left: 6px;
}

.group {
  border-top: 1px dashed var(--vp-c-divider);
  padding-top: 8px;
  margin-top: 8px;
}

.group:first-child {
  border-top: none;
  margin-top: 0;
  padding-top: 0;
}

.group-head {
  display: flex;
  align-items: center;
  gap: 7px;
  width: 100%;
  appearance: none;
  border: none;
  background: transparent;
  padding: 3px 0;
  cursor: pointer;
  color: var(--vp-c-text-1);
  text-align: left;
}

.group-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--branch-accent);
  flex-shrink: 0;
}

.group-name {
  font-size: 13px;
  font-weight: 600;
}

.group-count {
  font-family: var(--vp-font-family-mono);
  font-size: 11px;
  color: var(--vp-c-text-3);
}

.hidden-badge {
  margin-left: auto;
  font-family: var(--vp-font-family-mono);
  font-size: 11px;
  color: var(--branch-accent);
  background: color-mix(in srgb, var(--branch-accent) 13%, transparent);
  padding: 1px 6px;
  border-radius: 999px;
}

.group-head .chevron {
  margin-left: auto;
}

.group-head .hidden-badge + .chevron {
  margin-left: 2px;
}

.leaf-list {
  list-style: none;
  margin: 4px 0 0;
  padding: 0 0 0 18px;
}

.leaf-list li {
  position: relative;
  font-size: 12.5px;
  line-height: 1.75;
  color: var(--vp-c-text-2);
  padding-left: 10px;
}

.leaf-list li::before {
  content: '';
  position: absolute;
  left: 0;
  top: 0.78em;
  width: 4px;
  height: 4px;
  border-radius: 50%;
  background: var(--branch-accent);
  opacity: 0.65;
}

.collapsed-summary {
  margin-top: 8px;
  padding: 7px 10px;
  border-radius: 8px;
  font-size: 12px;
  color: var(--branch-accent);
  background: color-mix(in srgb, var(--branch-accent) 10%, transparent);
}

@media (max-width: 768px) {
  .mindmap-canvas {
    padding: 18px 12px;
  }

  .branch-grid {
    grid-template-columns: 1fr;
  }
}
</style>
