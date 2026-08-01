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
import hashlib
import asyncio
import logging
import time
from pathlib import Path
from datetime import datetime

# ── 把项目根目录加入 sys.path，确保 src 包可正常导入 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr

from src.config import DATA_DIR, INDEX_DIR, ERC_DATA_DIR, ERC_INDEX_DIR
from src.pipeline.rag_pipeline import RAGPipeline
from src.utils.helpers import get_logger

logger = get_logger("web_app")


# ════════════════════════════════════════════════════════════
# 全局状态（Global State）
# ════════════════════════════════════════════════════════════

# RAG 管道单例 —— 延迟初始化，首次问答时才加载模型和索引
_pipeline: RAGPipeline | None = None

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
    if _pipeline is None:
        logger.info("[WebApp] 首次使用，初始化 RAGPipeline（加载模型+索引）...")
        _pipeline = RAGPipeline(use_rewrite=True)
        logger.info("[WebApp] RAGPipeline 就绪 ✓")
    return _pipeline


# ── 知识库语言选项映射 ──
# 中文年报用默认索引（index_dir=None 走 config.INDEX_DIR，lang="zh"）
# 英文年报用独立的 ERC 索引（index_erc/，lang="en"，BM25 用英文分词）
# 切换语言时，BGE-M3 / Reranker 模型是共享的，只换索引文件，不会重复占显存
LANG_OPTIONS = {
    "🇨🇳 中文年报（德明利等11家）": {"index_dir": None, "lang": "zh"},
    "🇬🇧 英文年报（TransUnion等20家）": {"index_dir": ERC_INDEX_DIR, "lang": "en"},
}


def switch_kb_lang(lang_label: str) -> str:
    """根据下拉框选择的语言，切换 pipeline 使用的索引。

    参数:
        lang_label: 下拉框显示的中文/英文标签
    返回:
        状态提示文字（显示在状态栏）
    """
    opt = LANG_OPTIONS.get(lang_label, LANG_OPTIONS["🇨🇳 中文年报（德明利等11家）"])
    pipeline = get_pipeline()
    pipeline.switch_index(opt["index_dir"], opt["lang"])
    logger.info(f"[WebApp] 切换知识库 → {lang_label}")
    return f"🔄 已切换到 {lang_label}"


def get_sha1_map() -> dict[str, str]:
    """构建 PDF 文件 SHA1 → 文件名 的映射（带缓存）。

    引用标注中存的是 PDF 的 SHA1 哈希（如 '52cca6c1...'），
    用户看不懂，需要转成文件名（如 '德明利：2025年年度报告.pdf'）。

    同时扫描中文 PDF 目录和英文 PDF 目录，确保两套知识库的引用都能正确显示。
    """
    global _sha1_cache
    if _sha1_cache is None:
        _sha1_cache = {}
        # 扫描中文年报目录
        for pdf_path in DATA_DIR.glob("*.pdf"):
            try:
                sha1 = hashlib.sha1(pdf_path.read_bytes()).hexdigest()
                _sha1_cache[sha1] = pdf_path.name
            except Exception:
                pass  # 跳过读取失败的文件
        # 扫描英文年报目录（ERC 评测用的 20 份英文 PDF）
        for pdf_path in ERC_DATA_DIR.glob("*.pdf"):
            try:
                sha1 = hashlib.sha1(pdf_path.read_bytes()).hexdigest()
                _sha1_cache[sha1] = pdf_path.name
            except Exception:
                pass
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
        stat = pdf_path.stat()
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

    success, failed = [], []
    total = len(files)

    for i, file_obj in enumerate(files):
        # 兼容不同 Gradio 版本的文件对象格式
        src_path = _resolve_file_path(file_obj)
        fname = src_path.name
        progress(i / total, desc=f"正在上传 {fname}...")

        try:
            dst = DATA_DIR / fname
            # 同名文件加时间戳后缀，避免覆盖
            if dst.exists():
                dst = DATA_DIR / f"{dst.stem}_{int(time.time())}{dst.suffix}"
            shutil.copy2(str(src_path), str(dst))
            success.append(dst.name)
            logger.info(f"[WebApp] 上传成功: {dst.name}")
        except Exception as e:
            failed.append(f"{fname}（{e}）")
            logger.error(f"[WebApp] 上传失败: {fname}: {e}")

    progress(1.0, desc="上传完成")

    # 构建状态消息
    parts = []
    if success:
        parts.append(f"✅ 成功上传 {len(success)} 个文件：{'、'.join(success)}")
    if failed:
        parts.append(f"❌ 失败 {len(failed)} 个：{'、'.join(failed)}")
    parts.append("")
    parts.append(
        "💡 **提示：** 新上传的 PDF 需要重建索引后才能被检索。\n"
        "请在终端运行：`python run_chunking.py && python run_indexing.py`"
    )

    return "\n\n".join(parts), format_kb_overview()


def _resolve_file_path(file_obj) -> Path:
    """从 Gradio 文件对象中提取实际路径（兼容不同版本）。"""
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

    # 按 cited_index 去重（同一上下文可能跨多页，只展示一次）
    shown: set[int] = set()
    for ref in references:
        idx = ref.get("cited_index", 0)
        if idx in shown:
            continue
        shown.add(idx)

        company = ref.get("company", "未知")
        page = ref.get("page_index", 0)  # 0-based
        fname = sha1_to_name(ref.get("pdf_sha1", ""))

        lines.append(f"**[{idx}]** 📄 {fname} · {company} · 第 {page + 1} 页")

    # 性能指标（面试演示时很有说服力）
    total_time = result.get("total_time", 0)
    gen_time = result.get("gen_timing", 0)
    usage = result.get("usage", {})
    lines.append("")
    lines.append(
        f"*⏱ 总耗时 {total_time:.1f}s（LLM 生成 {gen_time:.1f}s）"
        f" · Token 消耗 {usage.get('total_tokens', 0)}*"
    )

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


async def answer_question(message: str, history: list, use_rewrite: bool = True):
    """问答处理函数（异步）。

    流程：
      1. 把用户消息加入对话历史
      2. 在线程池中执行 RAGPipeline.ask()（阻塞操作，不能直接在事件循环里跑）
      3. 如果 RAG 检索到相关内容 → 展示带引用的答案
         如果没检索到（N/A）→ 降级为普通 AI 对话 + 提示未找到
      4. 把助手回复加入历史并返回

    参数:
        message: 用户输入的问题
        history: 当前对话历史（Gradio messages 格式：[{role, content}, ...]）
        use_rewrite: 是否启用 Query 改写（HyDE + Multi-Query）

    返回:
        (updated_history, citation_details_md, status_md)
    """
    if not message or not message.strip():
        return history, "", ""

    # 先把用户消息加入历史（界面上立即显示）
    history = history + [{"role": "user", "content": message}]

    try:
        pipeline = get_pipeline()

        # asyncio.to_thread：把阻塞的 RAG 调用放到线程池执行，
        # 这样 Gradio 的事件循环不会被卡住，界面保持响应。
        result = await asyncio.to_thread(
            pipeline.ask, message.strip(), use_rewrite
        )

        # ── 判断 RAG 是否真正检索到了有用内容 ──
        # 条件：答案为 N/A，或者没有任何引用来源
        is_na = (
            result.get("value", "").strip().upper() == "N/A"
            or not result.get("references")
        )

        if is_na:
            # 知识库没找到 → 直接告知用户，不做降级对话（避免 LLM 编造内容）
            total_t = result.get("total_time", 0)
            answer_md = (
                "⚠️ **知识库中未检索到与您问题相关的内容。**\n\n"
                "可能的原因：\n"
                "- 该信息不在当前知识库收录的年报中\n"
                "- 问题表述与年报原文差异较大\n\n"
                "建议：换个关键词或问法重试。"
            )
            details_md = "*本次未使用知识库检索结果*"
            status_md = f"⚠️ 未检索到相关内容 · 检索耗时 {total_t:.1f}s"
        else:
            # 正常 RAG 回答
            answer_md = format_answer_markdown(result)
            details_md = format_citation_details(result)
            n_ctx = len(result.get("parent_contexts", []))
            total_t = result.get("total_time", 0)
            status_md = f"✅ 回答完成 · 检索到 {n_ctx} 个相关段落 · 总耗时 {total_t:.1f}s"

    except Exception as e:
        logger.error(f"[WebApp] 问答出错: {e}", exc_info=True)
        answer_md = f"❌ 出错了：{e}"
        details_md = f"*错误详情：{e}*"
        status_md = f"❌ 错误：{e}"

    # 把助手回复加入历史
    history = history + [{"role": "assistant", "content": answer_md}]

    return history, details_md, status_md


async def _fallback_chat(message: str, history: list) -> str:
    """RAG 未检索到内容时的降级对话。

    直接调用 DeepSeek 进行普通对话（不限制"只用上下文回答"），
    让 AI 像正常聊天一样回复，同时在末尾提示知识库未找到。

    为什么需要这个？
    - 用户可能说"你好"、"谢谢"、"你是谁"等闲聊，这些不需要检索知识库
    - 也可能问了知识库里确实没有的问题，AI 至少可以礼貌地回应
    - 比冷冰冰的 "N/A" 体验好得多
    """
    from src.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

    # 构建对话上下文（取最近 6 轮，避免 token 超限）
    messages = [{"role": "system", "content": (
        "你是一个企业年报知识库助手。当前用户的提问在知识库中没有找到相关内容，"
        "请你以友好、专业的方式回应。如果是闲聊（如打招呼、感谢等），正常回应即可。"
        "如果是知识性问题，坦诚告知知识库中暂无相关信息，并尝试给出通用建议。"
        "回复简洁，不超过 200 字。"
    )}]

    # 加入最近的对话历史（让 AI 知道上下文）
    for msg in history[-12:]:
        role = "user" if msg.get("role") == "user" else "assistant"
        # 只取纯文本，去掉 Markdown 格式
        content = msg.get("content", "")
        if role == "assistant" and "---" in content:
            content = content.split("---")[0].strip()
        if content:
            messages.append({"role": role, "content": content})

    try:
        from openai import OpenAI
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model=DEEPSEEK_MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=512,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        reply = response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning(f"[WebApp] 降级对话调用失败: {e}")
        reply = "抱歉，我暂时无法回答这个问题。"

    # 加上知识库提示
    reply += "\n\n---\n*💡 提示：以上为普通对话回复，知识库中未检索到相关内容。*"
    return reply


# ════════════════════════════════════════════════════════════
# Tab 3：检索可视化 —— 格式化 & 事件处理
# ════════════════════════════════════════════════════════════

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


async def retrieve_and_visualize(question: str, use_rewrite: bool = True, lang_label: str = None):
    """检索可视化处理函数（异步）。

    只执行检索管道（不调用 LLM 生成答案），速度更快，
    完整展示 Query改写 → 混合检索 → Small-to-Big → Rerank 全过程。

    返回:
        (summary_md, chunks_table_data, chunk_detail_md)
    """
    if not question or not question.strip():
        return "*请输入问题*", [], "*无详情*"

    try:
        # 按选中的知识库切换索引（与问答对话共用同一个 pipeline 单例）
        if lang_label:
            switch_kb_lang(lang_label)
        pipeline = get_pipeline()

        # 根据是否启用改写，选择不同的检索方法
        if use_rewrite:
            result = await asyncio.to_thread(pipeline.search, question.strip())
        else:
            result = await asyncio.to_thread(pipeline.search_simple, question.strip())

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
        title="企业 RAG 知识库问答系统",
        # Gradio 6 中 theme 和 css 已移至 launch()，见下方启动入口
    ) as demo:

        # ── 顶部标题 ──
        gr.Markdown(
            "# 🏢 企业 RAG 知识库问答系统\n"
            "基于 **DeepSeek v4 Flash + BGE-M3 + FAISS** 的年报智能问答 · "
            "语义切片 · 混合检索 · Rerank 重排序 · 引用溯源"
        )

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
                    gr.Markdown("### 📤 上传 PDF 年报")
                    pdf_upload = gr.File(
                        file_count="multiple",
                        file_types=[".pdf"],
                        label="选择 PDF 文件（支持批量）",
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
                # 知识库语言选择（中文年报 / 英文年报）
                # 切换时只换索引文件，BGE-M3/Reranker 模型共享，不重复占显存
                kb_lang = gr.Dropdown(
                    choices=list(LANG_OPTIONS.keys()),
                    value="🇨🇳 中文年报（德明利等11家）",
                    label="知识库",
                    scale=2,
                )
                use_rewrite_chat = gr.Checkbox(
                    value=True,
                    label="启用 Query 改写",
                    scale=2,
                )
                clear_btn = gr.Button("🗑️ 清空对话", size="sm", scale=1)

            # 聊天框（Gradio 6 默认使用 messages 格式，支持 Markdown 渲染）
            chatbot = gr.Chatbot(
                height=420,
                placeholder="输入问题开始对话，例如：德明利2024年营业收入是多少？",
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
                    ["德明利2024年营业收入是多少？"],
                    ["顺络电子的主要产品有哪些？"],
                    ["What was the revenue of TD SYNNEX in 2023?"],
                    ["Who is the CEO of TransUnion?"],
                ],
                inputs=[msg_input],
                examples_per_page=4,
            )

            # 引用详情（可折叠面板，点击展开查看原文）
            with gr.Accordion("📚 引用来源详情（点击展开查看原文）", open=False):
                citation_details = gr.Markdown("*提问后此处显示引用原文*")

            # 状态栏
            qa_status = gr.Markdown()

            # ── 事件处理 ──
            # 包装一层：先按选中的知识库切换索引，再调用 async handler
            async def chat_respond(message, history, use_rewrite, lang_label):
                # 确保 pipeline 用的是当前选中的知识库（中英文切换）
                switch_kb_lang(lang_label)
                updated_history, details, status = await answer_question(
                    message, history, use_rewrite
                )
                # 返回 4 个值：更新后的历史 + 清空输入框 + 引用详情 + 状态
                return updated_history, "", details, status

            # Enter 键发送
            msg_input.submit(
                fn=chat_respond,
                inputs=[msg_input, chatbot, use_rewrite_chat, kb_lang],
                outputs=[chatbot, msg_input, citation_details, qa_status],
            )
            # 按钮发送
            send_btn.click(
                fn=chat_respond,
                inputs=[msg_input, chatbot, use_rewrite_chat, kb_lang],
                outputs=[chatbot, msg_input, citation_details, qa_status],
            )
            # 清空对话
            clear_btn.click(
                fn=lambda: ([], "", "*提问后此处显示引用原文*", ""),
                outputs=[chatbot, msg_input, citation_details, qa_status],
            )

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
                viz_rewrite = gr.Checkbox(value=True, label="Query 改写", scale=1)
                viz_btn = gr.Button("🔍 执行检索", variant="primary", scale=1)

            # 知识库语言选择（与问答对话独立，方便对比中英文检索效果）
            viz_lang = gr.Dropdown(
                choices=list(LANG_OPTIONS.keys()),
                value="🇨🇳 中文年报（德明利等11家）",
                label="知识库",
            )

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

            # ── 事件处理 ──
            async def viz_respond(question, use_rewrite, lang_label):
                return await retrieve_and_visualize(question, use_rewrite, lang_label)

            viz_btn.click(
                fn=viz_respond,
                inputs=[viz_input, viz_rewrite, viz_lang],
                outputs=[viz_summary, chunks_table, chunk_details],
            )
            viz_input.submit(
                fn=viz_respond,
                inputs=[viz_input, viz_rewrite, viz_lang],
                outputs=[viz_summary, chunks_table, chunk_details],
            )

        # ── 底部信息 ──
        gr.Markdown(
            "---\n"
            "*技术栈：DeepSeek v4 Flash · BGE-M3 · FAISS · BM25 · "
            "Cross-Encoder Reranker · Gradio*"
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
        server_name="0.0.0.0",  # 允许局域网访问（面试演示时方便其他设备查看）
        server_port=7860,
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