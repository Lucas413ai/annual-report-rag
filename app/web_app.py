"""
Phase 8：Gradio Web 界面
========================
企业 RAG 知识库问答系统的交互式 Web 界面，适合面试演示。

三个 Tab：
  📦 知识库管理 —— 查看已索引 PDF、上传新 PDF、索引统计
  💬 问答对话   —— 聊天式问答、引用标注（PDF名+页码）、来源溯源
  🔬 检索可视化 —— 检索管道各步骤详情、Top-K chunk 表格与原文

启动方式（在项目根目录下）：
    python -m app.web_app
    或
    python app/web_app.py

首次问答时会自动加载模型和索引（约 10-30 秒），之后复用。

技术要点（面试可讲）：
  1. RAGPipeline 全局单例 + 延迟加载，避免启动时阻塞
  2. 所有耗时操作用 async + asyncio.to_thread()，不阻塞 Gradio 事件循环
  3. 引用标注：LLM 输出 [n] 标记 → 反查父块 → 映射到 PDF 文件名 + 页码
  4. 检索可视化完整展示 Query改写 → 混合检索 → Small-to-Big → Rerank 全过程
"""

import sys
import json
import shutil
import asyncio
import os
from html import escape
from threading import RLock
from tempfile import NamedTemporaryFile
from uuid import uuid4
import time
from pathlib import Path
from datetime import datetime

# ── 把项目根目录加入 sys.path，确保 src 包可正常导入 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr

from src.agent import ReActAgent
from src.agent.assistant import AnnualReportAssistant
from src.finance.store import FinanceStore
from src.config import DATA_DIR, INDEX_DIR, DEEPSEEK_API_KEY
from src.pdf_loader.admission import check_report_pdf
from src.pipeline.rag_pipeline import RAGPipeline
from src.utils.helpers import compute_file_sha1, get_logger

logger = get_logger("web_app")


# ════════════════════════════════════════════════════════════
# 全局状态（Global State）
# ════════════════════════════════════════════════════════════

# RAG 管道单例 —— 延迟初始化，首次问答时才加载模型和索引
_pipeline: RAGPipeline | None = None
_state_lock = RLock()

# SHA1 → PDF 文件名 的缓存（避免每次都读文件算哈希）
_sha1_cache: dict[str, str] | None = None


def get_pipeline() -> RAGPipeline:
    """获取 RAG 管道全局单例。

    为什么用单例？
    - RAGPipeline 内部持有 Embedding 模型、FAISS 索引、Reranker 等重资源
    - 这些资源加载一次就够了，多次创建既慢又浪费内存
    - 单例模式保证整个 Web 应用共享同一份模型和索引
    """
    global _pipeline
    with _state_lock:
        if _pipeline is None:
            _pipeline = RAGPipeline(use_rewrite=True)
        return _pipeline


REACT_MODE = "ReAct 智能体"
BASELINE_MODE = "RAG 基线"
_assistants = {}


def _run_question(question, history, rewrite, mode, verify):
    if mode == REACT_MODE:
        with _state_lock:
            key = (rewrite, verify)
            if key not in _assistants:
                agent = None
                if DEEPSEEK_API_KEY and DEEPSEEK_API_KEY != "your_api_key_here":
                    agent = ReActAgent(get_pipeline(), verify=verify, use_rewrite=rewrite)
                _assistants[key] = AnnualReportAssistant(agent)
            assistant = _assistants[key]
        return assistant.ask(question, history)
    return get_pipeline().ask(question, use_rewrite=rewrite)


def _run_search(question, rewrite):
    return get_pipeline().search(question, use_rewrite=rewrite)


def get_sha1_map() -> dict[str, str]:
    global _sha1_cache
    with _state_lock:
        if _sha1_cache is None:
            names = {}
            for path in sorted(DATA_DIR.glob("*.pdf")):
                try:
                    check_report_pdf(path)
                    names[compute_file_sha1(path)] = path.name
                except (OSError, ValueError):
                    logger.warning("无法读取年报文件 %s", path.name)
            _sha1_cache = names
        return _sha1_cache


def sha1_to_name(sha1: str) -> str:
    """把 PDF SHA1 哈希转成可读文件名，找不到时返回截断的哈希。"""
    name = get_sha1_map().get(sha1)
    return name if name else f"{sha1[:12]}..."


# ════════════════════════════════════════════════════════════
# 辅助函数：索引信息 & PDF 列表
# ════════════════════════════════════════════════════════════

def get_index_info() -> dict | None:
    """读取 index/index_meta.json，返回索引构建时的统计信息。"""
    meta_path = INDEX_DIR / "index_meta.json"
    if not meta_path.exists():
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_pdf_list() -> list[dict]:
    """扫描 data/raw_pdfs/ 目录，返回所有 PDF 的基本信息。"""
    pdfs = []
    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        try:
            check_report_pdf(pdf_path)
            stat = pdf_path.stat()
        except (OSError, ValueError):
            continue
        pdfs.append({
            "文件名": pdf_path.name,
            "大小": f"{stat.st_size / 1024 / 1024:.1f} MB",
            "修改时间": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
        })
    return pdfs


def format_kb_overview() -> str:
    """生成「知识库管理」Tab 的概览 Markdown。"""
    info = get_index_info()
    pdfs = get_pdf_list()

    lines = ["## 📊 索引统计", ""]

    if info:
        lines.append("| 指标 | 数值 |")
        lines.append("|------|------|")
        lines.append(f"| 已索引公司数 | {len(info.get('companies', []))} |")
        lines.append(f"| 子块数量（检索单元） | {info.get('num_children', 0):,} |")
        lines.append(f"| 父块数量（上下文单元） | {info.get('num_parents', 0):,} |")
        lines.append(f"| FAISS 向量数 | {info.get('faiss_vectors', 0):,} |")
        lines.append(f"| 向量维度 | {info.get('embedding_dim', 0)} |")
        lines.append(f"| 索引构建时间 | {info.get('created_at', 'N/A')} |")
        lines.append(f"| 向量化耗时 | {info.get('embed_time_seconds', 0):.0f}s |")
        lines.append("")
        lines.append(f"**已索引公司：** {'、'.join(info.get('companies', []))}")
    else:
        lines.append(
            "> ⚠️ 尚未构建索引。请先在终端运行：\n"
            "> ```\n> python run_chunking.py\n> python run_indexing.py\n> ```"
        )

    lines += ["", f"## 📁 PDF 文件（{len(pdfs)} 份）", ""]
    if pdfs:
        lines.append("| 文件名 | 大小 | 修改时间 |")
        lines.append("|--------|------|----------|")
        for p in pdfs:
            lines.append(f"| {p['文件名']} | {p['大小']} | {p['修改时间']} |")
    else:
        lines.append("> 目录为空，请上传 PDF 文件。")

    return "\n".join(lines)


# ════════════════════════════════════════════════════════════
# Tab 1：知识库管理 —— 事件处理函数
# ════════════════════════════════════════════════════════════

def upload_pdfs(files, progress=gr.Progress(track_tqdm=False)) -> tuple[str, str]:
    """处理 PDF 批量上传：复制到 data/raw_pdfs/ 并刷新概览。

    参数:
        files: Gradio File 组件返回的文件对象列表
        progress: Gradio 进度条（自动注入，用于显示上传进度）

    返回:
        (status_message, kb_overview_markdown)
    """
    if not files:
        return "⚠️ 未选择任何文件", format_kb_overview()

    global _sha1_cache
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    success, failed = [], []
    total = len(files)

    for i, file_obj in enumerate(files):
        # 兼容不同 Gradio 版本的文件对象格式
        src_path = _resolve_file_path(file_obj)
        fname = src_path.name
        progress(i / total, desc=f"正在上传 {fname}...")

        try:
            if src_path.suffix.lower() != ".pdf":
                raise ValueError("请上传中文年报 PDF")
            with NamedTemporaryFile(suffix=".tmp", dir=DATA_DIR, delete=False) as temp:
                temporary = Path(temp.name)
            try:
                shutil.copy2(src_path, temporary)
                check_report_pdf(temporary)
                with _state_lock:
                    dst = DATA_DIR / fname
                    if dst.exists():
                        if compute_file_sha1(dst) == compute_file_sha1(temporary):
                            success.append(dst.name)
                            continue
                        dst = DATA_DIR / f"{dst.stem}_{uuid4().hex[:10]}{dst.suffix}"
                    temporary.replace(dst)
            finally:
                temporary.unlink(missing_ok=True)
            success.append(dst.name)
            logger.info(f"[WebApp] 上传成功: {dst.name}")
        except Exception as e:
            failed.append(f"{fname}（{e}）")
            logger.error(f"[WebApp] 上传失败: {fname}: {e}")

    progress(1.0, desc="上传完成")

    # 构建状态消息
    parts = []
    if success:
        with _state_lock:
            _sha1_cache = None
        parts.append(f"已接收 {len(success)} 个文件，同名同内容自动复用。{'、'.join(success)}")
        try:
            summary = FinanceStore().sync(DATA_DIR)
            parts.append(f"财务库更新 {summary['indexed']} 份，保留 {summary['unchanged']} 份，共 {summary['facts']} 条指标。")
            if summary["rejected"]:
                parts.append("以下文件未能通过财务表校验，请检查标题、报告年度及表头。"
                             + "、".join(summary["rejected"]))
        except Exception as error:
            logger.warning("Finance sync failed (%s)", type(error).__name__)
            parts.append("财务表同步失败，请检查文件后运行 python run_finance.py。")
    if failed:
        parts.append(f"❌ 失败 {len(failed)} 个：{'、'.join(failed)}")
    parts.append("")
    parts.append(
        "财务表与全文检索分别更新。新文件需要重建索引才能用于原文分析。\n"
        "请在终端依次运行 `python run_chunking.py` 和 `python run_indexing.py`，再重启网页服务。"
    )

    return "\n\n".join(parts), format_kb_overview()


def _resolve_file_path(file_obj) -> Path:
    """从 Gradio 文件对象中提取实际路径（兼容不同版本）。"""
    if isinstance(file_obj, (str, Path)):
        return Path(file_obj)
    if hasattr(file_obj, "name"):       # NamedTemporaryFile 风格
        return Path(file_obj.name)
    if hasattr(file_obj, "path"):       # FileData 风格（Gradio 5+）
        return Path(file_obj.path)
    return Path(str(file_obj))          # 兜底：直接当路径字符串


# ════════════════════════════════════════════════════════════
# Tab 2：问答对话 —— 格式化 & 事件处理
# ════════════════════════════════════════════════════════════

def format_answer_markdown(result: dict) -> str:
    """把 RAGPipeline.ask() 的结果格式化为聊天气泡中的 Markdown。

    展示内容：
      - 答案正文（保留 [n] 引用标记）
      - 引用来源列表（[n] → PDF 文件名 + 公司 + 页码）
      - 耗时和 Token 用量
    """
    answer = result.get("answer", "N/A")
    references = result.get("references", [])

    lines = [answer, "", "---", "**📚 引用来源**", ""]

    if not references:
        lines.append("> 无引用来源（答案可能为 N/A，表示知识库中未找到相关信息）")
        return "\n".join(lines)

    shown = set()
    for ref in references:
        idx = ref.get("cited_index", 0)
        sha1 = ref.get("pdf_sha1", "")
        page = ref.get("page_index")
        key = (idx, sha1, page)
        if key in shown:
            continue
        shown.add(key)
        company = ref.get("company") or "未知"
        fname = ref.get("file_name") or sha1_to_name(sha1)
        location = f"第 {page + 1} 页" if isinstance(page, int) else "报告元数据"
        lines.append(f"**[{idx}]** {escape(fname)} · {escape(company)} · {location}")

    total_time = result.get("total_time", 0)
    tokens = result.get("usage", {}).get("total_tokens", 0)
    token_label = "智能体 Token" if "rounds" in result else "答案生成 Token"
    lines.extend(["", f"*用时 {total_time:.1f} 秒 · {token_label} {tokens}*"])
    return "\n".join(lines)


def format_citation_details(result: dict) -> str:
    """生成引用来源的详细 Markdown（显示在 Accordion 折叠面板中）。

    展示每个被引用父块的完整原文，方便面试官验证答案的溯源准确性。
    """
    cited_indices = result.get("cited_indices", [])
    parent_contexts = result.get("parent_contexts", [])

    if not cited_indices or not parent_contexts:
        return "*无引用详情（答案可能为 N/A）*"

    lines = ["### 📖 被引用的原文段落", ""]

    for idx in cited_indices:
        pos = idx - 1  # LLM 输出的编号是 1-based，列表是 0-based
        if pos < 0 or pos >= len(parent_contexts):
            continue

        ctx = parent_contexts[pos]
        company = ctx.get("company", "未知")
        pages = ctx.get("page_nums", [])
        text = ctx.get("text", "").strip()
        score = ctx.get("rerank_score", "N/A")

        # 页码转为 1-based 显示（和 PDF 阅读器中的页码一致）
        pages_display = "、".join(str(p + 1) for p in pages) if pages else "N/A"
        score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"

        lines.append(f"#### [{idx}] {company} · 第 {pages_display} 页")
        lines.append(f"*Rerank 相关性分数：{score_str}*")
        lines.append("")
        # 用 Markdown blockquote 展示原文（最多 600 字，防止过长）
        preview = text[:600] + ("..." if len(text) > 600 else "")
        lines.append(f"> {preview}")
        lines.append("")

    return "\n".join(lines)


def format_agent_details(result: dict) -> str:
    lines = []
    for record in result.get("evidence", []):
        label = escape(record.get("file_name") or record.get("company") or "年报")
        pages = "、".join(str(num + 1) for num in record.get("page_indexes", []))
        if pages:
            label += f" · 第 {pages} 页"
        quote = escape(record.get("text", "")[:1000]).replace("\n", "\n> ")
        lines.extend([f"**{record['id']} · {label}**", "> " + quote, ""])
    return "\n".join(lines) if lines else "*暂无可展示的引用证据*"


def format_tool_trace(result: dict) -> str:
    labels = {
        "search_reports": "检索年报", "lookup_reports": "查询报告信息",
        "read_report_page": "核对原页", "calculate": "计算", "verify_answer": "核验答案",
        "lookup_financials": "查询年报财务表",
    }
    rows = []
    for entry in result.get("trace", []):
        tool = labels.get(entry["tool"], entry["tool"])
        elapsed = entry.get("elapsed_seconds", 0)
        evidence = "、".join(entry.get("evidence_ids", []))
        row = f"- 第 {entry['round']} 轮 · {tool} · {entry.get('status', '')} · {elapsed:.2f} 秒"
        if evidence:
            row += f" · 证据 {evidence}"
        rows.append(row)
    return "\n".join(rows) if rows else "*暂无工具调用记录*"


async def answer_question(
    message, history, use_rewrite=True, mode=BASELINE_MODE, verify=True,
):
    history = history or []
    if not message or not message.strip():
        return history, "", "", ""
    question = message.strip()
    chat = history + [{"role": "user", "content": question}]
    if mode != REACT_MODE and (not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "your_api_key_here"):
        answer = "请配置生成模型服务。可在检索可视化页查看年报证据。"
        return chat + [{"role": "assistant", "content": answer}], "", "待配置模型", ""
    try:
        result = await asyncio.to_thread(
            _run_question, question, history, use_rewrite, mode, verify
        )
        status = result.get("status")
        trace = format_tool_trace(result) if mode == REACT_MODE else ""
        if status == "chat":
            answer, details, label = result["answer"], "", "对话"
        elif status == "clarification":
            answer = result.get("answer") or "请补充公司名称、报告期或财务指标。"
            details, label = "", "需要补充信息"
        elif status == "error":
            answer = "本次问答失败，请检查模型服务与索引。"
            details, label = "", "问答执行失败"
        elif result.get("value") == "N/A" or not result.get("references"):
            answer = result["answer"] if result.get("reason") == "needs_retrieval" else "当前知识库中的证据不足，无法核实该问题。"
            details, label = "", "证据不足"
        else:
            answer = format_answer_markdown(result)
            details = format_agent_details(result) if mode == REACT_MODE else format_citation_details(result)
            label = "回答完成"
        if result.get("route") == "finance":
            label += " · 财务表查询"
        elif mode == REACT_MODE and result.get("rounds"):
            label += f" · {result.get('rounds', 0)} 轮决策"
        label += f" · {result.get('total_time', 0):.1f} 秒"
    except FileNotFoundError:
        answer = "找不到中文年报索引，请先构建索引。"
        details, label, trace = "", "索引缺失", ""
    except Exception:
        logger.exception("问答执行失败")
        answer = "本次问答失败，请检查模型服务与索引。"
        details, label, trace = "", "问答执行失败", ""
    return chat + [{"role": "assistant", "content": answer}], details, label, trace


def format_search_summary(result: dict) -> str:
    """格式化检索管道的概要信息（Query 改写、各步骤耗时等）。"""
    timing = result.get("timing", {})
    queries = result.get("queries_used", [])
    hyde_doc = result.get("hyde_doc")
    child_results = result.get("child_results", [])
    parent_contexts = result.get("parent_contexts", [])

    lines = [
        "### 🔍 检索管道概要",
        "",
        f"**原始问题：** {result.get('query', '')}",
        "",
        f"**改写后查询数：** {len(queries)} 条",
    ]

    # 展示改写后的多条查询（用 <details> 折叠，避免占用太多空间）
    if len(queries) > 1:
        lines += ["", "<details><summary>📝 查看改写后的查询</summary>", ""]
        for i, q in enumerate(queries[:5], 1):
            lines.append(f"{i}. {q[:120]}{'...' if len(q) > 120 else ''}")
        lines += ["", "</details>"]

    # HyDE 生成的假设文档
    if hyde_doc:
        lines += ["", "<details><summary>🤖 HyDE 假设文档</summary>", ""]
        lines.append(f"> {hyde_doc[:400]}{'...' if len(hyde_doc) > 400 else ''}")
        lines += ["", "</details>"]

    # 各步骤耗时表格
    lines += [
        "", "**⏱ 各步骤耗时：**", "",
        "| 步骤 | 耗时 |",
        "|------|------|",
        f"| Query 改写（HyDE + Multi-Query） | {timing.get('rewrite', 0):.1f}s |",
        f"| 混合检索（Dense + BM25 + RRF） | {timing.get('retrieval', 0):.1f}s |",
        f"| Small-to-Big 上下文扩展 | {timing.get('expansion', 0):.2f}s |",
        f"| Rerank 重排序（Cross-Encoder） | {timing.get('rerank', 0):.2f}s |",
        f"| **总计** | **{timing.get('total', 0):.1f}s** |",
        "",
        f"**检索漏斗：** {len(child_results)} 个子块命中 → "
        f"{len(parent_contexts)} 个父块上下文（Rerank Top-{len(parent_contexts)}）",
    ]

    return "\n".join(lines)


def format_chunk_details(parent_contexts: list[dict]) -> str:
    """格式化所有父块的完整详情（Markdown，显示在 Accordion 中）。"""
    if not parent_contexts:
        return "*无检索结果*"

    lines = ["### 📋 检索到的父块详情", ""]

    for i, ctx in enumerate(parent_contexts, 1):
        company = ctx.get("company", "N/A")
        pages = ctx.get("page_nums", [])
        pages_str = "、".join(str(p + 1) for p in pages) if pages else "N/A"
        rerank = ctx.get("rerank_score", "N/A")
        rrf = ctx.get("best_rrf_score", 0)
        num_hits = ctx.get("num_hits", 0)
        text = ctx.get("text", "").strip()

        rerank_str = f"{rerank:.4f}" if isinstance(rerank, (int, float)) else "N/A"

        lines.append(f"#### #{i} · {company} · 第 {pages_str} 页")
        lines.append(
            f"*Rerank: {rerank_str} · RRF: {rrf:.4f} · "
            f"命中子块: {num_hits} · 文本长度: {len(text)} 字*"
        )
        lines.append("")
        preview = text[:500] + ("..." if len(text) > 500 else "")
        lines.append(f"> {preview}")
        lines += ["", "---", ""]

    return "\n".join(lines)


async def retrieve_and_visualize(question: str, use_rewrite: bool = True):
    """检索可视化处理函数（异步）。

    只执行检索管道（不调用 LLM 生成答案），速度更快，
    完整展示 Query改写 → 混合检索 → Small-to-Big → Rerank 全过程。

    返回:
        (summary_md, chunks_table_data, chunk_detail_md)
    """
    if not question or not question.strip():
        return "*请输入问题*", [], "*无详情*"

    try:
        result = await asyncio.to_thread(_run_search, question.strip(), use_rewrite)

        # 1. 检索概要
        summary_md = format_search_summary(result)

        # 2. Top-K 父块表格（Dataframe 用）
        parent_contexts = result.get("parent_contexts", [])
        table_data = []
        for rank, ctx in enumerate(parent_contexts, 1):
            pages = ctx.get("page_nums", [])
            pages_str = "、".join(str(p + 1) for p in pages) if pages else "N/A"
            rerank = ctx.get("rerank_score", 0)
            rrf = ctx.get("best_rrf_score", 0)
            text_preview = ctx.get("text", "")[:80].replace("\n", " ")

            table_data.append([
                rank,
                ctx.get("company", "N/A"),
                pages_str,
                f"{rerank:.4f}" if isinstance(rerank, (int, float)) else "N/A",
                f"{rrf:.4f}" if isinstance(rrf, (int, float)) else "N/A",
                text_preview + "...",
            ])

        # 3. 完整 chunk 详情
        detail_md = format_chunk_details(parent_contexts)

        return summary_md, table_data, detail_md

    except Exception as e:
        logger.error(f"[WebApp] 检索出错: {e}", exc_info=True)
        return f"❌ 检索出错：{e}", [], f"*错误详情：{e}*"


# ════════════════════════════════════════════════════════════
# UI 布局（gr.Blocks + gr.Tab）
# ════════════════════════════════════════════════════════════

def create_ui() -> gr.Blocks:
    """构建完整的 Gradio 界面。

    布局结构：
      标题
      ├── Tab 1: 📦 知识库管理
      ├── Tab 2: 💬 问答对话
      └── Tab 3: 🔬 检索可视化
      底部信息
    """
    with gr.Blocks(
        title="中文企业年报问答",
        # Gradio 6 中 theme 和 css 已移至 launch()，见下方启动入口
    ) as demo:

        gr.Markdown("# 中文企业年报问答")

        # ════════════════════════════════════════
        # Tab 1：📦 知识库管理
        # ════════════════════════════════════════
        with gr.Tab("📦 知识库管理"):
            with gr.Row():
                # 左侧：索引统计 + PDF 列表
                with gr.Column(scale=2):
                    kb_overview = gr.Markdown(value=format_kb_overview())
                    refresh_btn = gr.Button("🔄 刷新信息", size="sm")

                # 右侧：PDF 上传区
                with gr.Column(scale=1):
                    gr.Markdown("### 上传中文年报 PDF")
                    pdf_upload = gr.File(
                        file_count="multiple",
                        file_types=[".pdf"],
                        label="选择可选取正文的 PDF 文件（支持批量）",
                    )
                    upload_btn = gr.Button("⬆️ 上传并保存", variant="primary")
                    upload_status = gr.Markdown()

            # 事件绑定
            upload_btn.click(
                fn=upload_pdfs,
                inputs=[pdf_upload],
                outputs=[upload_status, kb_overview],
            )
            refresh_btn.click(
                fn=lambda: format_kb_overview(),
                outputs=[kb_overview],
            )

        # ════════════════════════════════════════
        # Tab 2：💬 问答对话
        # ════════════════════════════════════════
        with gr.Tab("💬 问答对话"):
            # 选项栏
            with gr.Row():
                qa_mode = gr.Radio(
                    choices=[REACT_MODE, BASELINE_MODE], value=REACT_MODE, label="问答模式", scale=2
                )
                use_rewrite_chat = gr.Checkbox(value=False, label="检索查询改写", scale=1)
                verify_answer = gr.Checkbox(value=True, label="ReAct 答案校验", scale=1)
                clear_btn = gr.Button("🗑️ 清空对话", size="sm", scale=1)

            # 聊天框（Gradio 6 默认使用 messages 格式，支持 Markdown 渲染）
            chatbot = gr.Chatbot(
                height=420,
                placeholder="输入问题，例如德明利 2025 年营业收入是多少？",
            )

            # 输入区
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="输入你的问题...（Enter 发送）",
                    scale=5,
                    show_label=False,
                )
                send_btn = gr.Button("发送 ➤", variant="primary", scale=1)

            # 示例问题（点击自动填入输入框，方便面试演示）
            gr.Examples(
                examples=[
                    ["德明利2025年营业收入是多少？"],
                    ["顺络电子2025年归母净利润是多少？"],
                    ["晶方科技和华明装备2025年谁的营业收入更高？"],
                    ["陕国投Ａ的股票代码是什么？"],
                ],
                inputs=[msg_input],
                examples_per_page=4,
            )

            # 引用详情（可折叠面板，点击展开查看原文）
            with gr.Accordion("📚 引用来源详情（点击展开查看原文）", open=False):
                citation_details = gr.Markdown("*提问后此处显示引用原文*")

            with gr.Accordion("智能体工具调用", open=False):
                tool_trace = gr.Markdown()
            qa_status = gr.Markdown()

            async def chat_respond(message, history, rewrite, mode, verify):
                updated, details, status, trace = await answer_question(
                    message, history, rewrite, mode, verify
                )
                return updated, "", details, status, trace

            chat_inputs = [msg_input, chatbot, use_rewrite_chat, qa_mode, verify_answer]
            chat_outputs = [chatbot, msg_input, citation_details, qa_status, tool_trace]
            msg_input.submit(fn=chat_respond, inputs=chat_inputs, outputs=chat_outputs)
            send_btn.click(fn=chat_respond, inputs=chat_inputs, outputs=chat_outputs)

            def clear_chat():
                return [], "", "", "", ""

            clear_btn.click(fn=clear_chat, outputs=chat_outputs)
            qa_mode.change(fn=clear_chat, outputs=chat_outputs)

        # ════════════════════════════════════════
        # Tab 3：🔬 检索可视化
        # ════════════════════════════════════════
        with gr.Tab("🔬 检索可视化"):
            gr.Markdown(
                "输入问题后，系统将展示完整的检索管道过程："
                "**Query 改写 → 混合检索 → Small-to-Big 扩展 → Rerank 重排序**"
            )

            with gr.Row():
                viz_input = gr.Textbox(
                    placeholder="输入问题查看检索过程...",
                    scale=4,
                    show_label=False,
                )
                viz_rewrite = gr.Checkbox(value=False, label="检索查询改写", scale=1)
                viz_btn = gr.Button("🔍 执行检索", variant="primary", scale=1)

            # 检索概要（改写详情 + 耗时分解）
            viz_summary = gr.Markdown()

            # Top-K 父块表格
            gr.Markdown("### 📊 Rerank 后的 Top-K 父块")
            chunks_table = gr.Dataframe(
                headers=["排名", "公司", "页码", "Rerank分数", "RRF分数", "文本预览"],
                datatype=["number", "str", "str", "str", "str", "str"],
                column_count=(6, "fixed"),  # Gradio 6 用 column_count 替代 col_count
                interactive=False,  # 只读表格
            )

            # 完整 chunk 文本（折叠面板）
            with gr.Accordion("📄 完整 Chunk 文本（点击展开）", open=False):
                chunk_details = gr.Markdown("*执行检索后此处显示详情*")

            viz_btn.click(
                fn=retrieve_and_visualize,
                inputs=[viz_input, viz_rewrite],
                outputs=[viz_summary, chunks_table, chunk_details],
            )
            viz_input.submit(
                fn=retrieve_and_visualize,
                inputs=[viz_input, viz_rewrite],
                outputs=[viz_summary, chunks_table, chunk_details],
            )

    return demo


# ════════════════════════════════════════════════════════════
# 启动入口
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    demo = create_ui()

    print("\n" + "=" * 60)
    print("  🏢 企业 RAG 知识库问答系统")
    print("  首次问答时会自动加载模型和索引（约 10-30 秒）")
    print("  浏览器访问: http://localhost:7860")
    print("=" * 60 + "\n")

    # Gradio 6：theme 和 css 通过 launch() 传入
    # 注意：Gradio 6 已移除 show_api 参数（API 文档默认隐藏，无需手动关闭）
    demo.launch(
        server_name=os.getenv("RAG_SERVER_HOST", "127.0.0.1"),
        server_port=int(os.getenv("RAG_SERVER_PORT", "7860")),
        share=False,            # 不创建公网链接（安全）
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="gray"),
        css="""
        /* ── 修复问题 1：三个 Tab 宽度统一 ── */
        /* 强制所有容器使用相同最大宽度，无论哪个 Tab 激活 */
        .gradio-container,
        .gradio-container .main,
        .gradio-container .wrap,
        .gradio-container .tabs,
        .gradio-container .tabitem {
            max-width: 1000px !important;
            margin-left: auto !important;
            margin-right: auto !important;
            width: 100% !important;
        }

        /* ── 修复问题 2：问答对话提问前后宽度不变化 ── */
        /* Chatbot 组件始终占满父容器宽度，不随内容收缩 */
        .chatbot, .wrap-inner, [data-testid="chatbot"] {
            width: 100% !important;
            min-width: 0 !important;
        }

        /* 隐藏 Gradio 默认 footer */
        footer { display: none !important; }
        """,
    )
