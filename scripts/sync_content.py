"""把 D:\\code\\cuda 下的笔记与项目 README 同步到文档站（一次性/可重复执行）。

用法：python scripts/sync_content.py
说明：只生成/覆盖由源文件派生的页面；首页、学习路线等手写页面不会被触碰。
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

SRC = Path(r"D:\code\cuda")
DOCS = Path(__file__).resolve().parent.parent / "docs"
VAULT = Path(r"C:\Users\jyc25\Documents\Obsidian Vault")

DAILY_LABELS = {
    "2026-11-17": "CUDA 工具包、基础概念与架构兼容",
    "2026-11-18": "线程组织、异步流与执行配置",
    "2026-11-19": "注释规范、内存 API 与 SM",
    "2026-11-20": "chunking、Runtime API 与错误处理",
    "2026-11-24": "AI Infra 七层架构与硬件接口",
    "2026-11-25": "推理引擎职责与量化初探",
    "2026-11-26": "推理排查、FlashAttention 与集群",
    "2026-11-27": "mini-kernels 项目与 Roofline 模型",
    "2026-11-28": "项目结构、两级归约与 pybind11",
    "2026-11-30": "基础练习、跨步循环与三层依赖",
    "2026-12-01": "项目一结构与 Git 流程",
    "2026-12-02": "mini-cuda-ops 结构与 common.cuh",
    "2026-12-03": "rmsnorm.cu 与 PagedAttention 插叙",
    "2026-12-04": "SM、Warp、SIMT 与矩阵乘法",
    "2026-12-07": "Softmax / Online Softmax 与线程形状",
    "2026-12-08": "warp shuffle、循环展开与 SGEMM",
    "2026-12-09": "kernels 目录复盘与融合收益",
    "2026-12-10": "Warp 归约与向量化访存边界",
    "2026-12-11": "nano-vLLM 源码地图与 Sequence",
    "2026-12-12": "Roofline 模型与显存管理基础",
    "2026-12-13": "共享内存分块与 GPU 内存层次",
    "2026-12-15": "共享内存分块、Tensor Core 与 FlashAttention",
    "2026-12-16": "三层框架、L2 调优与融合 RMSNorm",
    "2026-12-17": "L2 调优、RMSNorm 与端到端验证",
    "2026-12-23": "nano-vLLM 核心机制与 LLMEngine",
    "2026-12-24": "llm_engine.py 与 generate/add_request",
    "2026-12-25": "GPU 工作的两个层面与 Sequence 类",
    "2026-12-26": "BlockManager 基础语法",
    "2026-12-28-29": "xxhash 前缀哈希与带宽延迟量级",
    "2026-12-30": "PagedAttention、Continuous Batching 与异步架构",
    "2026-12-31": "为什么需要推理框架：四大痛点与解法",
}

PHASES = [
    "阶段一 · CUDA 基础（11-17 ~ 12-01）",
    "阶段二 · mini-cuda-ops 算子项目（12-02 ~ 12-09）",
    "阶段三 · 算子进阶与融合（12-10 ~ 12-17）",
    "阶段四 · nano-vLLM 与推理引擎（12-23 ~ 12-30）",
]


def write(rel: str, text: str) -> None:
    target = DOCS / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text.rstrip() + "\n", encoding="utf-8")
    print(f"  wrote {rel} ({len(text.splitlines())} lines)")


def demote_headings(text: str, base_level: int = 3) -> str:
    """把 Markdown 标题整体降低层级，避免与宿主页面的 h1/h2 冲突。"""
    result = []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            level = min(6, len(m.group(1)) + base_level - 1)
            result.append("#" * level + " " + m.group(2))
        else:
            result.append(line)
    return "\n".join(result)


def strip_relative_links(text: str) -> str:
    """把指向本地文件的相对 Markdown 链接降级为纯文本（站点内不存在这些文件）。"""

    def repl(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "/", "#", "mailto:")):
            return match.group(0)
        return label

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl, text)


def sync_cuda_lessons() -> None:
    mapping = {
        "00_总览与Colab环境.md": "cuda/00-overview.md",
        "01_第2章_CUDA编程基础.md": "cuda/01-cuda-basics.md",
        "02_第3章_CUDA程序结构.md": "cuda/02-program-structure.md",
        "03_第4章_GPU硬件与内存模型.md": "cuda/03-hardware-memory.md",
        "04_实战_AIInfra内核.md": "cuda/04-aiinfra-kernels.md",
    }
    for src_name, dst in mapping.items():
        content = (SRC / "learning" / "doc" / src_name).read_text(encoding="utf-8")
        content = content.replace("```cuda", "```cpp")
        write(dst, content)


def sync_projects() -> None:
    mini = (SRC / "projetc" / "README.md").read_text(encoding="utf-8")
    mini = strip_relative_links(mini).replace("```cuda", "```cpp")
    write("cuda/mini-cuda-ops.md", mini)

    samples = (SRC / "kernel_samples" / "学习路线.md").read_text(encoding="utf-8")
    samples = samples.replace("仓库已 clone 到 [repo/](repo)", "仓库已 clone 到本地 `kernel_samples/repo/`")
    samples = strip_relative_links(samples).replace("```cuda", "```cpp")
    write("cuda/kernel-samples.md", samples)


def sync_vllm_versions() -> None:
    # v0：目标 + 实现要点 + 架构说明
    v0_readme = (SRC / "vllm-v0" / "README.md").read_text(encoding="utf-8")
    v0_tail = v0_readme[v0_readme.index("## v0 目标"):]
    v0_arch = (SRC / "vllm-v0" / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    v0_arch_body = v0_arch.split("\n", 1)[1]
    v0_page = (
        "# v0：跑通最小推理\n\n"
        "v0 的目标是用 Qwen3 跑通一条最简自回归推理链路：加载权重、完成一次前向、"
        "按采样策略逐 token 生成并流式输出。本版不做 KV Cache、不做 Continuous Batching、"
        "不做算子优化，它们分别是 v1、v2、v3 要解决的问题。\n\n"
        + v0_tail.strip()
        + "\n\n---\n\n## 架构设计\n\n"
        + demote_headings(v0_arch_body.strip(), base_level=3).replace("### v0 架构说明", "", 1)
    )
    write("inference/vllm/v0.md", v0_page)

    # v1 ~ v4：README + ARCHITECTURE
    for version in ("v1", "v2", "v3", "v4"):
        readme = (SRC / f"vllm-{version}" / "README.md").read_text(encoding="utf-8")
        readme = strip_relative_links(readme)
        arch_path = SRC / f"vllm-{version}" / "docs" / "ARCHITECTURE.md"
        parts = [readme.strip()]
        if arch_path.exists():
            arch = arch_path.read_text(encoding="utf-8")
            arch_body = arch.split("\n", 1)[1] if arch.startswith("# ") else arch
            parts.append("---\n\n## 架构设计\n\n" + demote_headings(arch_body.strip(), base_level=3))
        write(f"inference/vllm/{version}.md", "\n\n".join(parts))

    # 总览：v0 README 中的演进表、文件树与迁移关系（去掉 v5 树，v5 单独成页）
    overview = v0_readme[: v0_readme.index("### v5：")]
    overview = strip_relative_links(overview)
    overview = overview.replace("# vllm-v0：跑通最小推理", "# 版本演进与文件树", 1)
    overview = overview.replace("### v0：跑通最小推理（当前已实现）", "### v0：跑通最小推理")
    overview += (
        "\n\n## 版本入口\n\n"
        "| 版本 | 文档 | 一句话 |\n"
        "| :--- | :--- | :--- |\n"
        "| v0 | [跑通最小推理](/inference/vllm/v0) | 无 KV Cache，每步重算全前缀 |\n"
        "| v1 | [KV Cache 与分页显存](/inference/vllm/v1) | 三态块池 + 页表 + 前缀缓存 |\n"
        "| v2 | [Continuous Batching](/inference/vllm/v2) | waiting/running、chunked prefill、PD 混跑 |\n"
        "| v3 | [单卡算子优化](/inference/vllm/v3) | 控制/数据/计算三面、CUDA Graph、算子融合 |\n"
        "| v4 | [单机多卡并行](/inference/vllm/v4) | TP / PP / DP、Worker 进程与通信面 |\n"
        "| v5 | [MoE 与 EP 规划](/inference/vllm/v5-plan) | 稀疏专家、grouped GEMM、专家并行 |\n"
    )
    write("inference/vllm/index.md", overview)


def _daily_sort_key(name: str) -> tuple[int, int, int, str] | None:
    m = re.match(r"日报_(\d{4})-(\d{1,2})-(\d{1,2})(?:&(\d{1,2}))?", name)
    if not m:
        return None
    year, month, day, day2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    return (year, month, int(day2) if day2 else day, name)


def _daily_slug(name: str) -> tuple[str, str] | None:
    m = re.match(r"日报_(\d{4})-(\d{1,2})-(\d{1,2})(?:&(\d{1,2}))?", name)
    if not m:
        return None
    year, month, day, day2 = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    slug = f"{year}-{month:02d}-{day:02d}"
    if day2:
        slug += f"-{int(day2):02d}"
    return slug, f"{year}-{month:02d}-{day:02d}"


def _phase_for(slug: str) -> str:
    if slug <= "2026-12-01":
        return PHASES[0]
    if slug <= "2026-12-09":
        return PHASES[1]
    if slug <= "2026-12-17":
        return PHASES[2]
    return PHASES[3]


def _strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2].lstrip("\n")
    return text


def _sanitize_image_name(name: str) -> str:
    stem = Path(name).stem
    suffix = Path(name).suffix.lower()
    m = re.match(r"Pasted image (\d+)", stem)
    if m:
        return f"{m.group(1)}{suffix}"
    return re.sub(r"[^\w.\-]+", "-", stem).strip("-") + suffix


def _resolve_image_path(name: str) -> Path | None:
    direct = VAULT / "image" / name
    if direct.exists():
        return direct
    for p in VAULT.rglob(name):
        return p
    return None


def _convert_daily_body(text: str, image_map: dict[str, str]) -> str:
    """转换 Obsidian 图片嵌入与高亮语法，保留日报原有结构与顺序。"""

    def image_repl(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        src = _resolve_image_path(name)
        if src is None:
            print(f"  [warn] 图片不存在：{name}")
            return f"*（图片缺失：{name}）*"
        dst_name = _sanitize_image_name(name)
        dst = DOCS / "public" / "logs-images" / dst_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        image_map[dst_name] = name
        alt = Path(name).stem.replace("|", " ").strip() or "image"
        return f"![{alt}](/logs-images/{dst_name})"

    text = re.sub(r"!\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", image_repl, text)
    # Obsidian 高亮 ==text== → <mark>text</mark>
    text = re.sub(r"==([^=\n]+)==", r"<mark>\1</mark>", text)

    # 逐行处理：转义以 <<< 开头的行（避免被 VitePress 当作代码片段导入语法），并补齐未闭合围栏
    lines: list[str] = []
    fence_open = False
    for line in text.splitlines():
        if re.match(r"^\s*(```|~~~)", line):
            fence_open = not fence_open
            lines.append(line)
            continue
        if not fence_open and re.match(r"^\s*<<<", line):
            line = re.sub(r"^(\s*)<<<", r"\1\\<<<", line)
        lines.append(line)
    if fence_open:
        lines.append("```")
    return "\n".join(lines)


def sync_daily_logs() -> None:
    """按日期顺序把学习日报整理为「学习日志」模块。"""
    candidates: list[tuple[tuple[int, int, int, str], Path, str]] = []
    # 11 月日报在 daywork；12 月起以 Obsidian Vault 版本为准
    daywork = SRC / "learning" / "daywork"
    if daywork.exists():
        for path in daywork.glob("日报_*.md"):
            if "2026-11-" not in path.name:
                continue
            key = _daily_sort_key(path.name)
            if key:
                candidates.append((key, path, "daywork"))
    if VAULT.exists():
        for path in VAULT.glob("日报_*.md"):
            key = _daily_sort_key(path.name)
            if key:
                candidates.append((key, path, "vault"))

    # 同一天多份时优先 Obsidian 版本（内容更完整）
    chosen: dict[str, tuple[tuple[int, int, int, str], Path]] = {}
    for key, path, origin in candidates:
        parsed = _daily_slug(path.name)
        if parsed is None:
            continue
        slug, prefix = parsed
        if slug in chosen and origin != "vault":
            continue
        chosen[slug] = (key, path)

    if not chosen:
        print("  [warn] 未找到任何日报文件，跳过学习日志同步")
        return

    ordered = sorted(chosen.items(), key=lambda item: item[1][0])
    phases: dict[str, list[dict[str, str]]] = {p: [] for p in PHASES}
    image_map: dict[str, str] = {}

    for slug, (_, path) in ordered:
        raw = path.read_text(encoding="utf-8")
        body = _strip_frontmatter(raw).strip()
        body = _convert_daily_body(body, image_map)
        if not body.startswith("# "):
            body = f"# 学习日报 · {slug}\n\n" + body
        write(f"logs/{slug}.md", body)
        label = DAILY_LABELS.get(slug, slug)
        phases[_phase_for(slug)].append(
            {"slug": slug, "label": label, "text": f"{slug} · {label}"}
        )

    # 生成侧边栏数据（config.mts 引入）
    sidebar = [
        {
            "text": "学习日志",
            "items": [{"text": "时间线与阶段总览", "link": "/logs/"}],
        }
    ]
    for phase in PHASES:
        if not phases[phase]:
            continue
        sidebar.append(
            {
                "text": phase,
                "collapsed": False,
                "items": [
                    {"text": item["text"], "link": f"/logs/{item['slug']}"}
                    for item in phases[phase]
                ],
            }
        )
    sidebar_file = DOCS / ".vitepress" / "logs-sidebar.mjs"
    sidebar_file.write_text(
        "// 由 scripts/sync_content.py 自动生成，请勿手动修改\n"
        "export const logsSidebar = "
        + json.dumps(sidebar, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"  wrote .vitepress/logs-sidebar.mjs ({len(ordered)} logs, {len(image_map)} images)")

    # 自动生成时间线索引页，保证新增日报无需手动改表
    def display_date(slug: str) -> str:
        m = re.match(r"^(\d{4}-\d{2}-\d{2})-(\d{2})$", slug)
        return f"{m.group(1)} ~ {m.group(2)}" if m else slug

    index_lines = [
        "# 学习日志（按日报时间线）",
        "",
        "这里保留每日学习日报的**原始顺序与结构**：理论理解、实操记录、踩坑与补充。"
        "与按主题重写的模块文档不同，日报记录的是当时真实的思考过程和问题，"
        "适合复盘「某个概念是怎么一步步搞懂的」。",
        "",
        "> 本页由 `scripts/sync_content.py` 根据日报自动生成，新增日报后重新运行同步脚本即可。",
        "",
    ]
    for phase in PHASES:
        items = phases.get(phase)
        if not items:
            continue
        index_lines.extend(
            [
                f"## {phase}",
                "",
                "| 日期 | 主题 | 日报 |",
                "| :--- | :--- | :--- |",
            ]
        )
        for item in items:
            index_lines.append(
                f"| {display_date(item['slug'])} | {item['label']} | [查看](/logs/{item['slug']}) |"
            )
        index_lines.append("")
    index_lines.extend(
        [
            "## 与主题文档的关系",
            "",
            "| 主题文档 | 对应日报阶段 |",
            "| :--- | :--- |",
            "| [CUDA 编程与算子优化](/cuda/) | 阶段一、阶段二、阶段三 |",
            "| [mini-cuda-ops](/cuda/mini-cuda-ops) | 阶段二、阶段三 |",
            "| [vLLM 从零实现](/inference/vllm/) | 阶段四（机制理解与源码对照） |",
            "| [nano-vLLM 源码解读](/inference/nano-vllm) | 阶段三、阶段四 |",
            "",
            "::: tip 更新方式",
            "在 Obsidian 写完新日报后，运行 `python scripts/sync_content.py`，"
            "本页、侧边栏、日报页面与截图会自动同步；随后提交并推送到 GitHub 即可上线。",
            ":::",
        ]
    )
    write("logs/index.md", "\n".join(index_lines))


def main() -> None:
    print("同步内容到 docs/ ...")
    sync_cuda_lessons()
    sync_projects()
    sync_vllm_versions()
    sync_daily_logs()
    print("完成。")


if __name__ == "__main__":
    main()
