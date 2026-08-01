# -*- coding: utf-8 -*-
"""
英文年报 PDF 解析器（PyMuPDF 版面感知版）
==========================================
专门适配 ERC 英文年报 PDF，与中文 loader.py 对称。

为什么不用 Marker？
    Marker（surya）在遇到超大表格/整页图时会让 GPU OCR 陷入死循环，
    且解析一份 200 页 PDF 需要 15~30 分钟。
    而 PyMuPDF 解析同样内容只需 2~3 秒，且不依赖 GPU、不会卡死。
    经实测，20 份 ERC 英文年报全部是文字版 PDF（非扫描），
    PyMuPDF 的 find_tables() 能准确识别绝大多数表格。

与中文 loader.py 的核心差异：
    1. 续行拼接加空格（英文单词之间必须有空格，否则 "revenueincreased"）
    2. 页眉页脚检测改为英文模式（"Annual Report"、"Page X of Y"、纯页码）
    3. 章节标记改为英文（"Note 12"、"Item 1."、"1. Revenue"）
    4. 表格检测双策略：先 "lines"（有框线，快），再 "text"（无框线，兜底）
    5. 目录页检测改为英文（"Table of Contents"、连续点号）

输出格式（与 loader.py 完全一致，下游管道无需修改）：
    [{"page_num": int, "text": str, "tables": [str, ...]}, ...]

用法:
    from src.pdf_loader.loader_en import EnglishPDFLoader
    loader = EnglishPDFLoader()
    pages = loader.load_pdf("report.pdf")
    # pages = [{"page_num": 0, "text": "...", "tables": ["| ... |"]}, ...]
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import fitz  # PyMuPDF

from src.utils.helpers import get_logger

logger = get_logger("loader_en")

# ============================================================
# 常量
# ============================================================
# 页面顶部 6% = 页眉候选区，底部 8% = 页脚候选区
HEADER_ZONE_RATIO = 0.06
FOOTER_ZONE_RATIO = 0.92

# 英文年报常见的章节/条目前缀
# 例如："1. Revenue"、"Note 12"、"Item 7."、"Section 3."、"(a) Overview"
_SECTION_MARKER_EN = re.compile(
    r'^\d+[\.\)]\s+[A-Z]'           # "1. Revenue"、"2) Overview"
    r'|^Note\s+\d+'                  # "Note 12 – Operating Segments"
    r'|^Item\s+\d+'                  # "Item 7. Management's Discussion"
    r'|^Section\s+\d+'              # "Section 3. Financial Statements"
    r'|^\([a-z]\)\s+[A-Z]'          # "(a) Overview"、"(b) Revenue"
    r'|^[A-Z][A-Z\s]{5,}$'          # 全大写标题行（如 "CONSOLIDATED BALANCE SHEETS"）
)

# 英文页眉页脚模式
_FOOTER_PAGE_PATTERN = re.compile(
    r'^Page\s+\d+\s*(of\s+\d+)?$',   # "Page 5 of 180"、"Page 12"
    re.IGNORECASE,
)
_FOOTER_PURE_NUMBER = re.compile(r'^\d{1,4}$')  # 纯数字页码 "12"、"207"
_HEADER_ANNUAL = re.compile(
    r'annual\s+report|form\s+10-?[kq]|consolidated\s+financial',
    re.IGNORECASE,
)


# ============================================================
# 几何计算（与 loader.py 相同）
# ============================================================

def _bbox_overlap_ratio(bbox_a: tuple, bbox_b: tuple) -> float:
    """计算 bbox_a 与 bbox_b 的重叠面积占 bbox_a 的比例。"""
    ix0 = max(bbox_a[0], bbox_b[0])
    iy0 = max(bbox_a[1], bbox_b[1])
    ix1 = min(bbox_a[2], bbox_b[2])
    iy1 = min(bbox_a[3], bbox_b[3])
    if ix0 >= ix1 or iy0 >= iy1:
        return 0.0
    intersection = (ix1 - ix0) * (iy1 - iy0)
    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    if area_a <= 0:
        return 0.0
    return intersection / area_a


# ============================================================
# 英文 PDF 加载器
# ============================================================

class EnglishPDFLoader:
    """
    英文年报 PDF 加载器（PyMuPDF 版面感知版）。

    与中文 PDFLoader 的区别：
    - 续行拼接加空格（英文必须）
    - 页眉页脚/章节标记/目录检测全部改为英文模式
    - 表格检测用双策略（lines + text），兼顾有框线和无框线表格

    用法:
        loader = EnglishPDFLoader()
        pages = loader.load_pdf("report.pdf")
    """

    def load_pdf(self, pdf_path: str | Path) -> list[dict]:
        """
        解析一份英文 PDF → 管道兼容格式。

        返回: [{"page_num": int, "text": str, "tables": [str]}, ...]
        """
        pdf_path = str(pdf_path)
        fname = Path(pdf_path).name
        logger.info(f"  PyMuPDF 解析(EN): {fname}")
        t0 = time.time()

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            logger.error(f"  无法打开 PDF: {fname}: {e}")
            return []

        if doc.is_encrypted:
            if not doc.authenticate(""):
                logger.error(f"  PDF 已加密: {fname}")
                doc.close()
                return []

        pages = []
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            text, tables, page_type = self._extract_page(page)

            # 跳过空白页和目录页
            if page_type == "empty":
                continue
            if page_type == "toc":
                continue

            if text or tables:
                pages.append({
                    "page_num": page_idx,
                    "text": text,
                    "tables": tables,
                })

        doc.close()

        elapsed = time.time() - t0
        total_tables = sum(len(p["tables"]) for p in pages)
        logger.info(f"    {len(pages)} 页, {total_tables} 表格 ({elapsed:.1f}s)")

        return pages

    # ============================================================
    # 内部方法：单页提取
    # ============================================================

    def _extract_page(self, page: fitz.Page) -> tuple[str, list[str], str]:
        """
        对单页执行版面感知提取。

        流程：
        1. find_tables() 双策略提取表格 → Markdown
        2. get_text("dict") 获取带坐标的文本块
        3. 过滤页眉页脚、排除表格区域内的文字
        4. 按阅读顺序排序
        5. 重组正文（英文续行加空格）
        6. 判断页面类型
        """
        page_height = page.rect.height

        # ── Step 1: 表格提取（双策略）──
        table_bboxes = []
        table_markdowns = []

        try:
            # 策略一：有框线表格（快、准，年报财务表格大多有框线）
            tf_lines = page.find_tables(strategy="lines")
            for table in tf_lines.tables:
                md = self._table_to_markdown(table)
                # 过滤假表格（LOGO、装饰线条等），只保留真数据表格
                if md and self._is_real_table(md):
                    table_bboxes.append(table.bbox)
                    table_markdowns.append(md)

            # 策略二：如果没找到有框线表格，退回文字对齐策略（兜底无框线表格）
            if not table_markdowns:
                tf_text = page.find_tables(strategy="text")
                for table in tf_text.tables:
                    md = self._table_to_markdown(table)
                    if md and self._is_real_table(md):
                        table_bboxes.append(table.bbox)
                        table_markdowns.append(md)
        except Exception as e:
            logger.debug(f"第 {page.number} 页表格提取失败: {e}")

        # ── Step 2: 获取带坐标的文本块 ──
        try:
            page_dict = page.get_text("dict")
        except Exception:
            return "", table_markdowns, "empty"

        # ── Step 3: 过滤文本块 ──
        valid_blocks = []
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:  # 跳过图片块
                continue

            block_bbox = block.get("bbox", (0, 0, 0, 0))
            block_text = self._get_block_text(block).strip()
            if not block_text:
                continue

            # 过滤页眉页脚
            if self._is_header_footer(block_text, block_bbox, page_height):
                continue

            # 排除表格区域内的文字（已用 Markdown 单独提取）
            if self._is_in_table_area(block_bbox, table_bboxes):
                continue

            valid_blocks.append(block)

        # ── Step 4: 按阅读顺序排序 ──
        valid_blocks.sort(key=lambda b: (
            round(b["bbox"][1] / 3) * 3,  # y 坐标按 3pt 精度分组
            b["bbox"][0],                  # 同行内按 x 排序
        ))

        # ── Step 5: 重组正文（英文版：续行加空格）──
        text = self._blocks_to_text_en(valid_blocks)

        # ── Step 6: 判断页面类型 ──
        page_type = self._detect_page_type(text, table_markdowns)

        return text, table_markdowns, page_type

    # ============================================================
    # 内部方法：文本处理（英文适配）
    # ============================================================

    @staticmethod
    def _get_block_text(block: dict) -> str:
        """从一个 dict 模式的文本块中提取纯文本。"""
        parts = []
        for line in block.get("lines", []):
            line_text = ""
            for span in line.get("spans", []):
                line_text += span.get("text", "")
            if line_text.strip():
                parts.append(line_text.strip())
        return "\n".join(parts)

    @staticmethod
    def _is_header_footer(text: str, bbox: tuple, page_height: float) -> bool:
        """
        判断是否是页眉/页脚（英文年报版）。

        第一层：无条件过滤（不看位置）
           - "Page 5 of 180" 格式
           - 纯数字页码 "12"
           - 极短文本（≤3字符）
        第二层：位置 + 内容
           - 顶部 6% 或底部 8% 区域
           - 且匹配英文年报页眉模式
        """
        text = text.strip()

        # 第一层：无条件过滤
        if _FOOTER_PAGE_PATTERN.match(text):
            return True
        if _FOOTER_PURE_NUMBER.match(text):
            return True
        if len(text) <= 3:
            return True

        # 第二层：位置 + 内容
        _, y0, _, y1 = bbox
        in_top = y0 < page_height * HEADER_ZONE_RATIO
        in_bottom = y1 > page_height * FOOTER_ZONE_RATIO

        if not (in_top or in_bottom):
            return False

        # 英文年报页眉模式："Annual Report 2022"、"Form 10-K" 等
        if _HEADER_ANNUAL.search(text) and len(text) < 100:
            return True

        return False

    @staticmethod
    def _is_in_table_area(block_bbox: tuple, table_bboxes: list, threshold: float = 0.5) -> bool:
        """判断文字块是否落在表格区域内。"""
        for tb in table_bboxes:
            if _bbox_overlap_ratio(block_bbox, tb) > threshold:
                return True
        return False

    @staticmethod
    def _blocks_to_text_en(blocks: list[dict]) -> str:
        """
        把排序好的文本块重组为连续英文正文。

        与中文版的关键差异：续行拼接时加空格。
        英文单词之间必须有空格，否则 "revenue" + "increased" → "revenueincreased"。

        拼接规则：
        - 块与块之间：双换行（段落边界）
        - 块内行：
          - 以句号/问号/感叹号结尾 → 换行（新句子）
          - 以章节标记开头 → 换行（新条目）
          - 否则 → 加空格拼接（同一句话的续行）
        """
        paragraphs = []

        for block in blocks:
            lines_text = []
            for line in block.get("lines", []):
                line_str = ""
                for span in line.get("spans", []):
                    line_str += span.get("text", "")
                line_str = line_str.strip()
                if line_str:
                    lines_text.append(line_str)

            if not lines_text:
                continue

            merged = lines_text[0]
            for i in range(1, len(lines_text)):
                current = lines_text[i]
                need_break = False

                # 前一行以句末标点结束 → 新句子
                if merged and merged[-1] in '.!?:;':
                    need_break = True

                # 当前行以章节标记开头 → 新条目
                if _SECTION_MARKER_EN.match(current):
                    need_break = True

                if need_break:
                    merged += '\n' + current
                else:
                    # 同一句话续行：加空格拼接（英文必须）
                    # 如果 merged 末尾已有空格或 current 以空格开头，不重复加
                    if merged and not merged.endswith(' ') and not current.startswith(' '):
                        merged += ' ' + current
                    else:
                        merged += current

            paragraphs.append(merged)

        result = "\n\n".join(paragraphs)
        # 清理多余空格（连续 3+ 个空格 → 1 个）
        result = re.sub(r' {3,}', ' ', result)
        return result.strip()

    # ============================================================
    # 内部方法：表格 → Markdown（与中文版相同）
    # ============================================================

    @staticmethod
    def _is_real_table(markdown: str) -> bool:
        """
        判断一个 Markdown 表格是否是"真表格"（而非 LOGO/装饰文字/标题碎片）。

        假表格的常见特征：
        - 行数太少（LOGO 碎片只有 2~3 行）
        - 空单元格占比过高（装饰线条切出的假表格大量空格）
        - 平均单元格文本太短（LOGO 字母碎片如 "O.S."、"K."）

        真数据表格（财务报表）：至少 3 行数据，空格少，单元格有实际内容。
        """
        lines = [l for l in markdown.split('\n') if l.strip()]
        # 去掉分隔行（| --- | --- |）
        data_lines = [l for l in lines if '---' not in l]
        if len(data_lines) < 3:  # 表头 + 至少 2 行数据
            return False

        # 解析所有单元格
        all_cells = []
        empty_count = 0
        for l in data_lines:
            cells = [c.strip() for c in l.split('|')]
            # split('|') 会在首尾产生空字符串，去掉
            cells = [c for c in cells if c != '' or True]  # 保留空单元格用于统计
            # 实际上用更简单的方式：统计非空 vs 空
            raw = l.split('|')[1:-1]  # 去掉首尾空元素
            for c in raw:
                c = c.strip()
                all_cells.append(c)
                if not c:
                    empty_count += 1

        if not all_cells:
            return False

        # 规则 1：空单元格超过 50% → 假表格（装饰线条切出的碎片）
        if empty_count / len(all_cells) > 0.5:
            return False

        # 规则 2：非空单元格的平均长度 < 4 字符 → 假表格（LOGO 碎片）
        non_empty = [c for c in all_cells if c]
        if non_empty:
            avg_len = sum(len(c) for c in non_empty) / len(non_empty)
            if avg_len < 4:
                return False

        return True

    @staticmethod
    def _table_to_markdown(table) -> str:
        """把 PyMuPDF Table 对象转成 Markdown 格式。"""
        try:
            data = table.extract()
        except Exception:
            return ""

        if not data or not data[0]:
            return ""

        cleaned_rows = []
        for row in data:
            cells = []
            for cell in row:
                if cell is None:
                    cells.append("")
                else:
                    cell_text = str(cell).replace('\n', ' ').strip()
                    cell_text = cell_text.strip('|').strip()
                    cells.append(cell_text)
            if all(c == "" for c in cells):
                continue
            cleaned_rows.append(cells)

        if not cleaned_rows:
            return ""

        max_cols = max(len(row) for row in cleaned_rows)
        for row in cleaned_rows:
            while len(row) < max_cols:
                row.append("")

        header = "| " + " | ".join(cleaned_rows[0]) + " |"
        separator = "| " + " | ".join(["---"] * max_cols) + " |"
        body_rows = ["| " + " | ".join(row) + " |" for row in cleaned_rows[1:]]

        return "\n".join([header, separator] + body_rows)

    # ============================================================
    # 内部方法：页面类型检测（英文版）
    # ============================================================

    @staticmethod
    def _detect_page_type(text: str, tables: list[str]) -> str:
        """
        检测页面类型（英文年报版）。

        类型：
        - "toc"：目录页（"Table of Contents"、连续点号）
        - "empty"：空白页
        - "normal"：正常内容页
        """
        stripped = text.strip()

        if len(stripped) < 30 and not tables:
            return "empty"

        # 目录页检测
        lines = stripped.split('\n')
        dot_leader_count = sum(
            1 for line in lines
            if '......' in line or '…………' in line or line.count('.') >= 5
        )
        if dot_leader_count >= 3:
            return "toc"

        # 英文目录标题
        lower = stripped.lower()
        if 'table of contents' in lower and len(stripped) < 5000:
            return "toc"
        if lower.startswith('contents') and len(stripped) < 4000:
            return "toc"

        return "normal"
