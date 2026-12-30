import { defineConfig } from 'vitepress'
import { katex } from '@mdit/plugin-katex'
import { logsSidebar } from './logs-sidebar.mjs'

// 本地开发默认 base='/'；部署到 GitHub Pages 项目页时设置 DOCS_BASE=/仓库名/
const base = process.env.DOCS_BASE || '/'

export default defineConfig({
  base,
  lang: 'zh-CN',
  title: 'AI Infra 手记',
  titleTemplate: ':title | AI Infra 手记',
  description:
    '从 CUDA 算子到 vLLM 推理引擎的从零实现学习笔记：CUDA 编程、算子优化、KV Cache、PagedAttention、Continuous Batching、TP / PP / DP 并行策略。',
  cleanUrls: true,
  ignoreDeadLinks: true,
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}logo.svg` }],
    ['meta', { name: 'theme-color', content: '#3b82f6' }]
  ],
  markdown: {
    lineNumbers: true,
    image: { lazyLoading: true },
    config(md) {
      md.use(katex, { throwOnError: false })
    }
  },
  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'AI Infra 手记',
    nav: [
      { text: '学习路线', link: '/guide/roadmap' },
      { text: 'CUDA 与算子', link: '/cuda/' },
      { text: '推理引擎', link: '/inference/' },
      { text: '分布式并行', link: '/distributed/' },
      { text: '学习日志', link: '/logs/' },
      { text: '关于', link: '/guide/about' }
    ],
    sidebar: {
      '/guide/': [
        {
          text: '开始',
          items: [
            { text: '学习路线', link: '/guide/roadmap' },
            { text: '关于本站', link: '/guide/about' },
            { text: '更新日志', link: '/guide/changelog' }
          ]
        }
      ],
      '/cuda/': [
        {
          text: 'CUDA 编程与算子优化',
          items: [{ text: '模块总览', link: '/cuda/' }]
        },
        {
          text: '题目驱动基础课',
          items: [
            { text: '00 · 总览与 Kaggle 环境', link: '/cuda/00-overview' },
            { text: '01 · CUDA 编程基础', link: '/cuda/01-cuda-basics' },
            { text: '02 · CUDA 程序结构', link: '/cuda/02-program-structure' },
            { text: '03 · GPU 硬件与内存模型', link: '/cuda/03-hardware-memory' },
            { text: '04 · 实战 AIInfra 内核', link: '/cuda/04-aiinfra-kernels' }
          ]
        },
        {
          text: '项目与题单',
          items: [
            { text: 'mini-cuda-ops：三类基础算子', link: '/cuda/mini-cuda-ops' },
            { text: 'CUDA Kernel Samples 路线', link: '/cuda/kernel-samples' }
          ]
        }
      ],
      '/inference/': [
        {
          text: '推理引擎',
          items: [{ text: '模块总览', link: '/inference/' }]
        },
        {
          text: 'vLLM 从零实现（v0 → v5）',
          items: [
            { text: '版本演进与文件树', link: '/inference/vllm/' },
            { text: 'v0 · 跑通最小推理', link: '/inference/vllm/v0' },
            { text: 'v1 · KV Cache 与分页显存', link: '/inference/vllm/v1' },
            { text: 'v2 · Continuous Batching', link: '/inference/vllm/v2' },
            { text: 'v3 · 单卡算子优化', link: '/inference/vllm/v3' },
            { text: 'v4 · 单机多卡并行', link: '/inference/vllm/v4' },
            { text: 'v5 · MoE 与 EP 规划', link: '/inference/vllm/v5-plan' }
          ]
        },
        {
          text: '源码阅读',
          items: [{ text: 'nano-vLLM 源码解读', link: '/inference/nano-vllm' }]
        }
      ],
      '/distributed/': [
        {
          text: '分布式并行',
          items: [{ text: '模块总览', link: '/distributed/' }]
        },
        {
          text: '知识章节',
          items: [
            { text: '硬件互联与卡间通信', link: '/distributed/interconnect' },
            { text: 'TP / PP / DP 三类并行', link: '/distributed/tp-pp-dp' }
          ]
        }
      ],
      '/logs/': logsSidebar
    },
    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索文档', buttonAriaLabel: '搜索文档' },
          modal: {
            noResultsText: '没有找到相关结果',
            resetButtonTitle: '清除查询条件',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' }
          }
        }
      }
    },
    outline: { level: [2, 3], label: '本页目录' },
    docFooter: { prev: '上一篇', next: '下一篇' },
    returnToTopLabel: '回到顶部',
    sidebarMenuLabel: '菜单',
    darkModeSwitchLabel: '主题',
    lightModeSwitchTitle: '切换到浅色模式',
    darkModeSwitchTitle: '切换到深色模式',
    footer: {
      message: '基于 VitePress 构建 · 内容来自本地实践与源码实现',
      copyright: 'Copyright © 2026 AI Infra 手记'
    }
  }
})
