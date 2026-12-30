# AI Infra 手记

基于 [VitePress](https://vitepress.dev/) 搭建的 AI Infra 学习文档站，内容来自 `D:\code\cuda` 下的实践项目：

- CUDA 基础课（`learning/doc`）
- mini-cuda-ops 算子优化与 benchmark（`projetc`）
- CUDA Kernel Samples 学习路线（`kernel_samples`）
- vLLM 从零实现 v0 ~ v4（`vllm-v0` ~ `vllm-v4`）
- nano-vLLM 源码解读（`projetct2`）
- 学习日志：按日期顺序整理的 30 篇学习日报（`learning/daywork` 与 Obsidian Vault 日报）

## 本地运行

```powershell
cd D:\code\aiinfra-guide
npm install
npm run docs:dev        # 开发预览 http://localhost:5173
npm run docs:build      # 构建静态文件到 docs/.vitepress/dist
npm run docs:preview    # 预览构建结果 http://localhost:4173
```

## 目录结构

```text
aiinfra-guide/
├── package.json
├── scripts/
│   └── sync_content.py          # 从 D:\code\cuda 同步派生页面
└── docs/
    ├── .vitepress/
    │   ├── config.mts           # 导航 / 侧边栏 / 搜索 / 主题配置
    │   └── theme/               # 自定义样式与首页模块卡片组件
    ├── public/logo.svg
    ├── index.md                 # 首页
    ├── guide/                   # 学习路线 / 关于 / 更新日志
    ├── cuda/                    # CUDA 编程与算子优化
    ├── inference/               # 推理引擎（vllm v0~v5、nano-vLLM）
    ├── distributed/             # 分布式并行
    └── logs/                    # 学习日志（按日报日期顺序，含自动同步的 30 篇日报）
```

## 更新内容

手写页面（`index.md`、`guide/*`、各模块 `index.md`、`logs/index.md`、`vllm/v5-plan.md`、`nano-vllm.md`、`distributed/*.md`）直接编辑对应的 Markdown 文件。

派生页面（CUDA 基础课、mini-cuda-ops、kernel-samples、vllm v0~v4 与 vllm 总览、`logs/2026-*.md` 日报与 `logs-sidebar.mjs`）在源项目或日报更新后执行：

```powershell
python scripts/sync_content.py
```

## 部署到 GitHub Pages

1. 在 GitHub 新建仓库（例如 `aiinfra-guide`），推送本目录到 `main` 分支；
2. 仓库 **Settings → Pages → Source** 选择 **GitHub Actions**；
3. 仓库已包含 `.github/workflows/deploy.yml`，推送后自动构建并发布；
4. 部署地址为 `https://<用户名>.github.io/<仓库名>/`。

本地模拟项目页构建：

```powershell
$env:DOCS_BASE="/aiinfra-guide/"
npm run docs:build
```

若部署到用户主页仓库（`<用户名>.github.io`）或自定义域名，保持 `DOCS_BASE` 不设置即可（默认 `/`）。

## 技术栈

- VitePress 1.6（Vue 3 + Vite）
- 默认本地全文搜索（MiniSearch），支持中文
- KaTeX（`@mdit/plugin-katex`）渲染日报中的 LaTeX 公式
- 深色 / 浅色主题切换
