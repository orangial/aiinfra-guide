# 关于本站

**AI Infra 手记** 是一个个人向的 AI 基础设施学习文档站，把本地练习项目中的实现过程、性能实测和踩坑记录整理成可检索、可复现的学习资料。

## 内容来源

本站内容对应本地 `D:\code\cuda` 下的实践项目：

| 站点模块 | 本地来源 | 说明 |
| :--- | :--- | :--- |
| CUDA 基础课 | `learning/doc/*.md` | 题目驱动的 CUDA 学习笔记（环境、编程基础、程序结构、硬件与内存模型、内核实战） |
| mini-cuda-ops | `projetc/` | Add+RMSNorm / Softmax / SGEMM 的 CUDA 多级实现、Triton 对照与 RTX 5060 Ti benchmark |
| Kernel 题单 | `kernel_samples/` | CUDA 高频算子题（reduce / transpose / gemv / sgemm）学习路线与技术细节 |
| vLLM 从零实现 | `vllm-v0` ~ `vllm-v4` | 每个版本独立可运行的推理引擎演进：KV Cache → Continuous Batching → 单卡优化 → 多卡并行 |
| nano-vLLM | `projetct2/` | 约 1200 行 Python 的轻量 vLLM 源码阅读与对照笔记 |
| 学习日志 | `learning/daywork/`、Obsidian Vault 日报 | 按日期顺序保留的学习日报原文，记录当时的理解、实操与踩坑 |

## 为什么做一个文档站

- **从「写过的代码」变成「讲得清楚的体系」**：项目目录适合开发，文档站适合按学习顺序串联概念与证据。
- **面试自检**：每个知识点都保留「要能回答的问题」和对应的实测数据，可以在面试前快速过一遍。
- **可复现**：所有命令、benchmark 口径、硬件参数都写明确，避免模糊表述。

## 站点技术栈

- [VitePress](https://vitepress.dev/)：基于 Markdown 的静态文档站，自带本地全文搜索、深色模式、侧边栏与大纲。
- 纯静态构建产物，可直接部署到 GitHub Pages / Cloudflare Pages / 自建 Nginx。
- 页面样式在默认主题上做了少量定制（渐变标题、模块卡片、卡片悬浮交互）。

## 本地运行

```bash
cd D:\code\aiinfra-guide
npm install
npm run docs:dev      # 本地预览，默认 http://localhost:5173
npm run docs:build    # 构建静态产物到 docs/.vitepress/dist
npm run docs:preview  # 预览构建产物
```

## 部署到 GitHub Pages（后续）

1. 在 GitHub 新建仓库（例如 `aiinfra-guide`），把 `D:\code\aiinfra-guide` 推送到 `main` 分支。
2. 仓库 **Settings → Pages** 中把 Source 设为 **GitHub Actions**。
3. 推送 `.github/workflows/deploy.yml`（仓库内已提供模板），构建时设置 `DOCS_BASE=/仓库名/`。
4. 构建完成后站点地址为 `https://<用户名>.github.io/<仓库名>/`。

::: info 关于内容范围
本站记录的是个人学习与实践过程，部分结论基于当前硬件（RTX 5060 Ti 16GB、Kaggle T4）和实测日志；换卡后数值会变化，请按 [学习路线](/guide/roadmap) 中的口径在同卡上重测。
:::
