<script setup lang="ts">
const modules = [
  {
    title: 'CUDA 编程与算子优化',
    tag: '基础 · 算子',
    desc: 'GPU 硬件与内存模型、CUDA 程序结构、Add+RMSNorm / Softmax / SGEMM 多级优化与实测数据。',
    meta: '7 篇 · 含 benchmark',
    link: '/cuda/',
    accent: 'rgba(59, 130, 246, 0.28)'
  },
  {
    title: '推理引擎：vLLM 从零实现',
    tag: '核心 · 推理',
    desc: '从最小自回归到 KV Cache、PagedAttention、Continuous Batching、算子优化与多卡并行的五版演进。',
    meta: '7 篇 · v0 → v5',
    link: '/inference/',
    accent: 'rgba(139, 92, 246, 0.28)'
  },
  {
    title: '分布式并行与通信',
    tag: '进阶 · 并行',
    desc: 'NVLink / NVSwitch / PCIe 互联、TP / PP / DP 切分方式、进程组与集合通信原语。',
    meta: '3 篇 · TP/PP/DP',
    link: '/distributed/',
    accent: 'rgba(16, 185, 129, 0.28)'
  },
  {
    title: 'nano-vLLM 源码阅读',
    tag: '源码 · 对照',
    desc: '对照从零实现版阅读约 1200 行 Python 的轻量 vLLM：调度、前缀缓存、KV 管理、Triton 注意力。',
    meta: '1 篇 · 源码对照',
    link: '/inference/nano-vllm',
    accent: 'rgba(245, 158, 11, 0.28)'
  },
  {
    title: '学习日志 · 按日报时间线',
    tag: '日报 · 复盘',
    desc: '按日期顺序保留 30 篇学习日报的原始记录：CUDA 入门、mini-cuda-ops 开发、nano-vLLM 阅读与推理引擎核心机制。',
    meta: '31 篇 · 11-17 → 12-31',
    link: '/logs/',
    accent: 'rgba(236, 72, 153, 0.26)'
  }
]

const updates = [
  { date: '2026-12-31', title: '新增算子学习路线思维导图：支持点击节点剪枝与折叠分支', link: '/' },
  { date: '2026-12-31', title: '新增 12-31 日报：为什么需要推理框架，四大痛点与解法', link: '/logs/2026-12-31' },
  { date: '2026-12-30', title: '新增「学习日志」模块：日报按时间线顺序整理，支持公式与截图', link: '/logs/' },
  { date: '2026-12-30', title: '站点上线：整理 CUDA 基础课、mini-cuda-ops 与 vLLM v0~v4 全部笔记', link: '/guide/changelog' },
  { date: '2026-12-29', title: 'vllm-v4 单机多卡并行：TP / PP / DP 实现与多进程 Worker', link: '/inference/vllm/v4' },
  { date: '2026-12-28', title: 'vllm-v3 单卡算子优化：三面拆分、CUDA Graph 与算子融合', link: '/inference/vllm/v3' }
]
</script>

<template>
  <div class="home-sections">
    <section class="module-section">
      <div class="section-head">
        <h2>知识模块</h2>
        <p>按学习顺序组织的 AI Infra 实战笔记，每个模块都对应本地可运行的代码与可复现的命令。</p>
      </div>
      <div class="module-grid">
        <a v-for="m in modules" :key="m.link" class="module-card" :href="m.link">
          <div class="module-glow" :style="{ background: `radial-gradient(circle, ${m.accent}, transparent 70%)` }"></div>
          <div class="module-top">
            <span class="module-tag">{{ m.tag }}</span>
            <span class="module-arrow">→</span>
          </div>
          <h3>{{ m.title }}</h3>
          <p class="module-desc">{{ m.desc }}</p>
          <div class="module-meta">{{ m.meta }}</div>
        </a>
      </div>
    </section>

    <section class="update-section">
      <div class="section-head">
        <h2>最近更新</h2>
        <p>持续把实现过程、性能实测与踩坑记录沉淀成可检索的文档。</p>
      </div>
      <div class="update-list">
        <a v-for="u in updates" :key="u.title" class="update-item" :href="u.link">
          <span class="update-date">{{ u.date }}</span>
          <span class="update-title">{{ u.title }}</span>
          <span class="update-arrow">↗</span>
        </a>
      </div>
    </section>
  </div>
</template>

<style scoped>
.home-sections {
  max-width: 1152px;
  margin: 0 auto;
  padding: 8px 24px 72px;
}

.section-head {
  margin-bottom: 22px;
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
}

.module-section {
  margin-top: 32px;
}

.module-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 16px;
}

.module-card {
  position: relative;
  display: flex;
  flex-direction: column;
  padding: 22px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
  text-decoration: none !important;
  overflow: hidden;
  transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.module-card:hover {
  transform: translateY(-3px);
  border-color: var(--vp-c-brand-1);
  box-shadow: 0 12px 32px rgba(59, 130, 246, 0.14);
}

.module-glow {
  position: absolute;
  top: -40px;
  right: -40px;
  width: 150px;
  height: 150px;
  border-radius: 50%;
  filter: blur(36px);
  pointer-events: none;
}

.module-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}

.module-tag {
  font-size: 12px;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 999px;
  color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
}

.module-arrow {
  color: var(--vp-c-text-3);
  font-size: 18px;
  transition: transform 0.2s ease;
}

.module-card:hover .module-arrow {
  transform: translateX(3px);
  color: var(--vp-c-brand-1);
}

.module-card h3 {
  margin: 0 0 8px;
  font-size: 18px;
  font-weight: 700;
  color: var(--vp-c-text-1);
}

.module-desc {
  margin: 0 0 16px;
  color: var(--vp-c-text-2);
  font-size: 14px;
  line-height: 1.7;
  flex: 1;
}

.module-meta {
  font-size: 12px;
  color: var(--vp-c-text-3);
}

.update-section {
  margin-top: 52px;
}

.update-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.update-item {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 12px 16px;
  border-radius: 10px;
  border: 1px solid transparent;
  background: var(--vp-c-bg-soft);
  text-decoration: none !important;
  transition: border-color 0.2s ease, background 0.2s ease;
}

.update-item:hover {
  border-color: var(--vp-c-brand-1);
}

.update-date {
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
  color: var(--vp-c-text-3);
  flex-shrink: 0;
}

.update-title {
  flex: 1;
  font-size: 14px;
  color: var(--vp-c-text-1);
}

.update-arrow {
  color: var(--vp-c-text-3);
  font-size: 14px;
}

@media (max-width: 768px) {
  .module-grid {
    grid-template-columns: 1fr;
  }

  .home-sections {
    padding: 8px 16px 48px;
  }
}
</style>
