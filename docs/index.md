---
layout: home
title: AI Infra 手记
hero:
  name: AI Infra 手记
  text: 从 CUDA 算子到 vLLM 推理引擎
  tagline: 把 AI Infra 的每一层都亲手实现一遍 —— GPU 内存模型、CUDA 算子优化、KV Cache / PagedAttention、Continuous Batching、算子融合与多卡并行，附真实性能数据与踩坑记录。
  image:
    src: /logo.svg
    alt: AI Infra 手记
  actions:
    - theme: brand
      text: 开始学习
      link: /guide/roadmap
    - theme: alt
      text: 推理引擎从零实现
      link: /inference/
    - theme: alt
      text: CUDA 算子优化
      link: /cuda/
features:
  - title: 代码驱动，而非概念堆砌
    details: 每个知识点都对应本地可运行的项目与命令：compileall 校验、寄存器统计、SASS 反汇编、GPU benchmark 日志均可复现。
  - title: 五版推理引擎演进
    details: vLLM v0 → v4 每版独立可运行，逐个补齐 KV Cache、分页显存、Continuous Batching、CUDA Graph、TP / PP / DP。
  - title: 诚实的性能口径
    details: 记录理论访存字节数、硬件峰值参数、测量噪声与负收益场景，不挑选单一好看数据点。
  - title: 面试验证导向
    details: 每个模块给出「要能回答」的自检问题，覆盖高频追问：为什么融合有效、如何算显存、何时不该开 CUDA Graph。
---

<ModuleGrid />

<SkillMindMap />
