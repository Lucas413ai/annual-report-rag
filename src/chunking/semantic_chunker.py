"""
语义切片模块 (Semantic Chunker) v3 — 双层语义切分
====================================================
基于 BGE-M3 句子嵌入的语义边界检测，同时生成父块和子块。

v3 核心改进（相比 v2）：
    - 子块也使用语义切分（不再用 200 字符硬切）
    - 表格作为不可分割的整体"句子"，永远不会被切断
    - 大表格 embedding 时截断（防止 CUDA OOM），但完整文本保留在 chunk 中

双层语义切分原理（面试重点）：
    Level 1（父块）：相邻句子相似度 < 0.5 → 主题级断点 → 父块（~800字）
    Level 2（子块）：父块内部相邻句子相似度 < 0.75 → 段落级断点 → 子块（~200字）

    为什么子块阈值更高（0.75 > 0.5）？
    阈值越高 → 越容易触发切分 → 块越小。
    父块要"大"（主题级），所以阈值低；子块要"小"（段落级），所以阈值高。

    为什么子块不需要额外 embedding？
    父块切分时已经计算了所有句子的向量。
    子块只是在父块内部复用这些向量，找更细粒度的断点。
    零额外计算开销。
"""

import re
import numpy as np
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DEVICE,
    PARENT_CHUNK_SIZE,
    SEMANTIC_BREAK_THRESHOLD,
    CHILD_SEMANTIC_THRESHOLD,
    TABLE_EMBED_MAX_CHARS,
)
from src.utils.helpers import get_logger

logger = get_logger("chunking")

# 年报中常见的章节编号前缀（用于句子分割时识别标题/段落起始）
_SECTION_MARKER = re.compile(
    r'^[一二三四五六七八九十]+[、.．]'   # 一、二、三、
    r'|^（[一二三四五六七八九十\d]+）'    # （一）（二）（1）
    r'|^\([一二三四五六七八九十\d]+\)'    # (一)(二)(1)
    r'|^\d+[、.．]\s'                     # 1. 2. 3.
    r'|^第[一二三四五六七八九十百]+[节章条]'  # 第一节、第二章
)


# ── 数据结构 ──────────────────────────────────────────────

@dataclass
class Sentence:
    """一个句子（或表格）及其元数据"""
    text: str            # 完整文本（表格可能很长）
    page_num: int        # 所在页码
    index: int           # 在文档中的全局序号
    is_table: bool = False  # 是否是表格（不可分割）
    # embedding 在编码后填充，repr=False 避免打印巨长向量
    embedding: np.ndarray = field(default=None, repr=False)


@dataclass
class ParentChunk:
    """
    父块：语义完整的一段文本。
    在 RAG 流程中，父块是最终喂给 LLM 的上下文单元。
    """
    parent_id: str                  # 唯一 ID，如 "狮头股份_p0001"
    text: str                       # 父块完整文本
    company: str                    # 公司名
    file_sha1: str                  # 来源 PDF 的 SHA1
    page_nums: list[int]            # 跨越的页码列表
    chunk_index: int                # 在文档中的序号（从 0 开始）
    sentence_range: tuple[int, int] # 包含的句子索引范围 [start, end)


@dataclass
class ChildChunk:
    """
    子块：语义完整的较小文本段。
    用于向量检索（精准定位），检索命中后通过 parent_id 扩展为父块上下文。
    """
    child_id: str             # 唯一 ID，如 "狮头股份_c00001"
    parent_id: str            # 所属父块 ID（核心映射字段）
    text: str                 # 子块文本
    company: str              # 公司名
    file_sha1: str            # 来源 PDF 的 SHA1
    page_nums: list[int]      # 跨越的页码
    chunk_index: int          # 子块全局序号
    parent_chunk_index: int   # 父块序号（溯源用）


# ── 表格行检测正则 ──────────────────────────────────────────

_TABLE_ROW = re.compile(r'^\|.*\|$')
_TABLE_SEP = re.compile(r'^\|[\s\-|]+\|$')


# ── 表格事实句生成 ──────────────────────────────────────────

def _table_to_context(table_text: str, company: str = "", last_title: str = "") -> str:
    """
    为表格生成轻量检索上下文（替代旧版 _table_to_facts）。

    为什么不再用事实句？
    旧版把表格打平成 "德明利2025年营业收入为10,789,100,246.68；..." 这种长串，
    存在三个问题：
      1. 列名/行名拼接顺序混乱，产生病句（"本年比上年增减营业收入为126.07%"）
      2. 漏列名导致语义错乱（"货币资金为8.22%" 实际是"占总资产比例"列的值）
      3. 一个 chunk 塞十几条事实句，embedding 语义被稀释，
         "总资产"这种靠后的信息被埋没，检索不到（天顺总资产漏答 N/A 的根因）

    新策略：
      表格本体保留 Markdown 原样（行列结构完整，LLM 能正确理解"哪个数字对应哪个指标"），
      只在前面加一句轻量上下文 = 公司名 + 表格标题 + 行标签关键词 + 列名关键词。
      既给 embedding 提供关键词锚点（公司名、指标名、年份），又不破坏表格结构，
      chunk 更短、语义更聚焦，靠后的指标也能被检索到。

    参数:
        table_text: Markdown 格式表格文本
        company: 公司名
        last_title: 表格前最近的标题上下文（如"六、主要会计数据和财务指标"）

    返回:
        上下文字符串；解析失败返回空字符串
    """
    lines = [l.strip() for l in table_text.split('\n') if l.strip()]

    # 过滤出真正的表格行
    table_lines = [l for l in lines if l.startswith('|') and l.endswith('|')]
    if len(table_lines) < 3:  # 至少：表头 + 分隔线 + 1 行数据
        return ""

    # 解析表头（第一行 |...|）
    header_cells = [c.strip() for c in table_lines[0].split('|')[1:-1]]

    # 跳过分隔线（| --- | --- |）
    data_start = 1
    if data_start < len(table_lines) and _TABLE_SEP.match(table_lines[data_start]):
        data_start = 2

    # 收集行标签（第一列）作为关键词，去重保序
    row_labels = []
    for row_line in table_lines[data_start:]:
        cells = [c.strip() for c in row_line.split('|')[1:-1]]
        if not cells:
            continue
        label = cells[0].replace(' ', '').replace('\n', '').strip()
        if label and label not in row_labels:
            row_labels.append(label)

    # 表头列名也作为关键词（去掉空列名），帮助匹配年份/期间
    col_keywords = [c.replace(' ', '') for c in header_cells if c.strip()]

    # 组装上下文：公司名 + 标题 + 行标签关键词 + 列名关键词
    parts = []
    if company:
        parts.append(company)
    if last_title:
        parts.append(last_title)
    # 行标签关键词（前 10 个，覆盖营收/利润/总资产等核心指标）
    if row_labels:
        parts.append("、".join(row_labels[:10]))
    # 列名关键词（前 6 个，如 2025年、2024年、本年比上年增减）
    if col_keywords:
        parts.append("、".join(col_keywords[:6]))

    return " ".join(parts) if parts else ""


# ── 中文句子分割 ──────────────────────────────────────────

def split_into_sentences(text: str, page_num: int, company: str = "") -> list[tuple[str, bool]]:
    """
    把一页文本拆成句子列表。

    返回:
        [(文本, 是否表格), ...] 列表
        表格行合并为不可分割的整体，标记 is_table=True

    年报文本的特殊处理：
    - 页眉/页脚/目录行 → 跳过
    - 连续 |...| 表格行 → 合并为一个整体（is_table=True）
    - 表格前附加：事实句（自然语言摘要）+ 前文标题上下文
    """
    lines = text.split('\n')
    sentences: list[tuple[str, bool]] = []
    buffer = ""
    last_title_context = ""

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1

        # 跳过空行
        if not line:
            continue

        # 跳过页脚
        if re.match(r'^\d+\s*/\s*\d+$', line):
            continue

        # 跳过页眉
        if '年年度报告' in line and len(line) < 50:
            continue

        # 跳过目录行
        if line.count('.') >= 4 or line.count('…') >= 2 or '......' in line:
            continue

        # 跳过纯数字/符号行
        if re.match(r'^[\d\s\.\,\-\%\/\:\：\（\）\(\)]+$', line):
            continue

        # 跳过极短行
        if len(line) <= 2:
            continue

        # ── 检测表格行 ──
        if _TABLE_ROW.match(line):
            table_lines = [line]
            while i < len(lines):
                next_line = lines[i].strip()
                if next_line and _TABLE_ROW.match(next_line):
                    table_lines.append(next_line)
                    i += 1
                else:
                    break

            # 过滤纯分隔线后检查是否有实际数据
            data_rows = [l for l in table_lines if not _TABLE_SEP.match(l)]
            if len(data_rows) < 2:
                continue

            table_text = "\n".join(table_lines)

            # 生成轻量上下文（公司名+标题+行标签关键词），增强 embedding 检索匹配
            # 不再用事实句打平表格（事实句会破坏表格行列语义，且稀释 embedding）
            context = _table_to_context(table_text, company, last_title_context)

            # 组装：轻量上下文 + 原表格（表格保持 Markdown 原样，行列结构完整）
            parts = []
            if context:
                parts.append(context)
            parts.append(table_text)
            table_text = "\n".join(parts)

            # 先把 buffer 中的正文存下来
            if buffer.strip() and len(buffer.strip()) >= 10:
                sentences.append((buffer.strip(), False))
            buffer = ""

            # 表格作为不可分割的整体
            sentences.append((table_text, True))
            continue

        # ── 普通文本行 ──
        buffer += line

        # 更新标题上下文
        if len(line) < 60 and (
            line.endswith('：') or line.endswith(':') or
            _SECTION_MARKER.match(line) or
            ('单位' in line and '元' in line)
        ):
            last_title_context = line

        # 句子边界
        if buffer and buffer[-1] in '。！？；':
            sentences.append((buffer.strip(), False))
            buffer = ""
        elif len(buffer) > 500:
            sentences.append((buffer.strip(), False))
            buffer = ""

    # 残余文本
    if buffer.strip() and len(buffer.strip()) >= 10:
        sentences.append((buffer.strip(), False))

    return sentences


# ── 语义切片器主类 ────────────────────────────────────────

class SemanticChunker:
    """
    基于 BGE-M3 的双层语义切片器。

    一次 encode，同时产出父块和子块。

    用法:
        chunker = SemanticChunker()
        parents, children = chunker.chunk_document(pages, "狮头股份", "c37ac...")
    """

    def __init__(self):
        """加载 BGE-M3 模型（本地路径，约 2 秒）"""
        logger.info(f"加载 Embedding 模型: {EMBEDDING_MODEL_NAME}")
        self.model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=EMBEDDING_DEVICE,
        )
        logger.info("模型加载完成 ✓")

    def chunk_document(
        self,
        pages: list[dict],
        company: str,
        file_sha1: str,
        parent_threshold: float = SEMANTIC_BREAK_THRESHOLD,
        child_threshold: float = CHILD_SEMANTIC_THRESHOLD,
        max_parent_size: int = PARENT_CHUNK_SIZE,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """
        对一份年报文档执行完整的双层语义切片。

        参数:
            pages: PDF 解析后的页面列表
            company: 公司名
            file_sha1: PDF 文件的 SHA1
            parent_threshold: 父块语义阈值（0.5 → 主题级切分）
            child_threshold: 子块语义阈值（0.75 → 段落级切分）
            max_parent_size: 父块目标大小（字符数）

        返回:
            (parent_chunks, child_chunks) 元组
        """
        # ── Step 1: 收集所有句子 ──
        all_sentences: list[Sentence] = []
        global_idx = 0

        for page in pages:
            page_text = page.get("text", "")
            page_num = page.get("page_num", 0)
            tables = page.get("tables", [])

            full_text = page_text
            if tables:
                full_text = page_text + "\n\n" + "\n\n".join(tables)

            if not full_text.strip():
                continue

            sents = split_into_sentences(full_text, page_num, company=company)
            for text, is_table in sents:
                if len(text) < 10:
                    continue
                all_sentences.append(Sentence(
                    text=text,
                    page_num=page_num,
                    index=global_idx,
                    is_table=is_table,
                ))
                global_idx += 1

        if not all_sentences:
            logger.warning(f"{company}: 没有提取到有效句子，跳过")
            return [], []

        logger.info(f"{company}: 共 {len(all_sentences)} 个句子，开始 embedding...")

        # ── Step 2: 批量 embedding ──
        # 关键：大表格截断后再 encode，防止 CUDA OOM
        embed_texts = []
        for s in all_sentences:
            if len(s.text) > TABLE_EMBED_MAX_CHARS:
                # 截断用于 embedding（完整文本保留在 s.text 中）
                embed_texts.append(s.text[:TABLE_EMBED_MAX_CHARS])
            else:
                embed_texts.append(s.text)

        embeddings = self.model.encode(
            embed_texts,
            batch_size=32,  # 减小 batch_size 进一步防止 OOM
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        for i, emb in enumerate(embeddings):
            all_sentences[i].embedding = emb

        # ── Step 3: 计算相邻句子的余弦相似度 ──
        similarities = []
        for i in range(len(all_sentences) - 1):
            sim = float(np.dot(
                all_sentences[i].embedding,
                all_sentences[i + 1].embedding,
            ))
            similarities.append(sim)

        logger.info(
            f"{company}: 相似度统计 → "
            f"均值={np.mean(similarities):.3f}, "
            f"中位数={np.median(similarities):.3f}, "
            f"最小={np.min(similarities):.3f}"
        )

        # ── Step 4: Level 1 — 父块切分（阈值 0.5）──
        parent_breaks = [i for i, sim in enumerate(similarities) if sim < parent_threshold]
        logger.info(f"{company}: Level 1 父块断点: {len(parent_breaks)} 个")

        parent_groups = self._group_sentences(all_sentences, parent_breaks)
        parent_groups = self._post_process(parent_groups, max_parent_size)

        # ── Step 5: Level 2 — 子块切分（阈值 0.75，在父块内部）──
        parent_chunks: list[ParentChunk] = []
        child_chunks: list[ChildChunk] = []
        child_global_idx = 0

        for p_idx, p_sents in enumerate(parent_groups):
            # 构建父块
            parent_text = "\n".join(s.text for s in p_sents)
            page_nums = sorted(set(s.page_num for s in p_sents))

            parent = ParentChunk(
                parent_id=f"{company}_p{p_idx:04d}",
                text=parent_text,
                company=company,
                file_sha1=file_sha1,
                page_nums=page_nums,
                chunk_index=p_idx,
                sentence_range=(p_sents[0].index, p_sents[-1].index + 1),
            )
            parent_chunks.append(parent)

            # 在父块内部做 Level 2 语义切分 → 子块
            child_groups = self._split_parent_semantically(
                p_sents, child_threshold
            )

            for c_sents in child_groups:
                child_text = "\n".join(s.text for s in c_sents)
                child_pages = sorted(set(s.page_num for s in c_sents))

                child = ChildChunk(
                    child_id=f"{company}_c{child_global_idx:05d}",
                    parent_id=parent.parent_id,
                    text=child_text,
                    company=company,
                    file_sha1=file_sha1,
                    page_nums=child_pages,
                    chunk_index=child_global_idx,
                    parent_chunk_index=p_idx,
                )
                child_chunks.append(child)
                child_global_idx += 1

        logger.info(
            f"{company}: 最终 → {len(parent_chunks)} 父块, "
            f"{len(child_chunks)} 子块 ✓"
        )
        return parent_chunks, child_chunks

    # ── 内部方法 ──

    def _split_parent_semantically(
        self,
        sentences: list[Sentence],
        threshold: float,
    ) -> list[list[Sentence]]:
        """
        在一个父块内部，用语义相似度做更细粒度的切分 → 子块。

        复用父块阶段已经算好的 embedding，零额外计算。

        规则：
        - 如果父块只有 1-2 个句子 → 整体作为一个子块
        - 如果语义切分后某个子块太大（>500字）→ 按句子边界再细分
        - 表格句子永远不切断
        """
        if len(sentences) <= 2:
            return [sentences]

        # 计算父块内部相邻句子的相似度
        internal_sims = []
        for i in range(len(sentences) - 1):
            sim = float(np.dot(
                sentences[i].embedding,
                sentences[i + 1].embedding,
            ))
            internal_sims.append(sim)

        # 找子块断点（阈值更高 → 切得更细）
        child_breaks = [i for i, sim in enumerate(internal_sims) if sim < threshold]

        # 按断点分组
        child_groups = self._group_sentences(sentences, child_breaks)

        # 后处理：过大的子块按句子边界再切（但不切表格）
        result = []
        for group in child_groups:
            group_len = sum(len(s.text) for s in group)
            if group_len > 600 and len(group) > 2:
                # 太大 → 按句子边界贪心切分
                sub = self._split_large_chunk(group, 300)
                result.extend(sub)
            else:
                result.append(group)

        return result

    def _group_sentences(
        self,
        sentences: list[Sentence],
        break_indices: list[int],
    ) -> list[list[Sentence]]:
        """按断点把句子列表分组。"""
        groups = []
        start = 0
        for bi in break_indices:
            end = bi + 1
            groups.append(sentences[start:end])
            start = end
        groups.append(sentences[start:])
        return groups

    def _post_process(
        self,
        chunks: list[list[Sentence]],
        max_size: int,
        min_size: int = 100,
    ) -> list[list[Sentence]]:
        """后处理：合并碎片、切分超大块。"""
        # 合并过小的块
        merged = []
        buffer = []

        for chunk in chunks:
            chunk_len = sum(len(s.text) for s in chunk)
            if chunk_len < min_size and buffer:
                buffer.extend(chunk)
            else:
                if buffer:
                    merged.append(buffer)
                buffer = list(chunk)

        if buffer:
            merged.append(buffer)

        # 切分过大的块
        result = []
        for chunk in merged:
            chunk_len = sum(len(s.text) for s in chunk)
            if chunk_len > max_size * 2:
                sub_chunks = self._split_large_chunk(chunk, max_size)
                result.extend(sub_chunks)
            else:
                result.append(chunk)

        return result

    def _split_large_chunk(
        self,
        sentences: list[Sentence],
        target_size: int,
    ) -> list[list[Sentence]]:
        """
        把超大块按句子边界切分。
        表格句子作为整体，不从中间截断。
        """
        sub_chunks = []
        current = []
        current_len = 0

        for sent in sentences:
            current.append(sent)
            current_len += len(sent.text)

            if current_len >= target_size:
                sub_chunks.append(current)
                current = []
                current_len = 0

        if current:
            sub_chunks.append(current)

        return sub_chunks
