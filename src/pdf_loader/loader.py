"""
PDF 加载与解析模块 v2（版面感知版）
====================================
职责：把 data/raw_pdfs/ 下的年报 PDF 解析成结构化数据。

v2 改进点（相比 v1）：
    1. 【核心】用 PyMuPDF get_text("dict") 替代 get_text("text")
       → 获取每个文字块的坐标（x, y），按阅读顺序排列
       → 解决 v1 中表格数据被打散、多栏内容交叉混乱的问题
    2. 基于位置 + 内容模式检测页眉页脚，在提取阶段就去除
       → 解决每页重复的"XX公司2025年年度报告"和"N / 207"污染切块的问题
    3. 用 PyMuPDF find_tables() 提取表格，输出 Markdown 格式
       → 保留行列结构，LLM 能正确理解"哪个数字对应哪个指标"
    4. 表格区域从正文中排除，避免同一段内容出现两次
    5. 检测噪声页（目录页、空白页），标记 page_type 供下游过滤

设计原则：
    - 公开接口（PageDocument、JSON 格式）与 v1 完全兼容
    - 下游的切片、检索、生成模块不需要任何修改
    - 只是 JSON 里存的文本质量大幅提升

输出格式（每页一个 PageDocument，与 v1 一致）：
    - page_num: 页码（从 0 开始）
    - text: 清理后的正文文本（已去除页眉页脚、表格区域）
    - tables: 该页的表格（Markdown 格式列表）
    - metadata: 文件级元数据 + page_type（页面类型标记）
"""

from __future__ import annotations

import json
from tempfile import NamedTemporaryFile
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf as fitz

from src.config import DATA_DIR, PROCESSED_DIR
from src.pdf_loader.admission import check_report_pdf
from src.utils.helpers import (
    clean_text,
    compute_file_sha1,
    get_logger,
    truncate_text,
)

# 本模块的日志器
logger = get_logger("pdf_loader")
PARSE_CACHE_VERSION = 2


# ============================================================
# 常量：页眉页脚检测参数
# ============================================================
# 页面顶部 6% 区域视为"页眉候选区"
HEADER_ZONE_RATIO = 0.06
# 页面底部 6% 区域视为"页脚候选区"
FOOTER_ZONE_RATIO = 0.94

# 年报中常见的章节编号前缀（用于段落分行判断）
# 例如："一、公司基本情况"、"（一）主营业务"、"1. 营业收入"
_SECTION_MARKER = re.compile(
    r'^[一二三四五六七八九十]+[、.．]'   # 一、二、三、
    r'|^（[一二三四五六七八九十\d]+）'    # （一）（二）（1）
    r'|^\([一二三四五六七八九十\d]+\)'    # (一)(二)(1)
    r'|^\d+[、.．]\s'                     # 1. 2. 3.
    r'|^第[一二三四五六七八九十百]+[节章条]'  # 第一节、第二章
)


# ============================================================
# 数字断行修复：年报 PDF 中长金额常被排版断行（跨行/跨 span），
# 拼接后出现 "80,624,401.3 7" 这种错误形态，导致数字失真。
# 用正则把被空格打断的数字片段合并回正常数字。
# 注意：只匹配带小数点或千分位逗号的数字，避免误伤 "2025 年" 这种正常间隔。
# ============================================================

# 形态1：含小数点的数字 + 空格 + 数字，如 "80,624,401.3 7" → "80,624,401.37"
_BROKEN_NUM_DECIMAL = re.compile(r'(\d[\d,]*\.\d+)\s+(\d)')
# 形态2：千分位逗号后两位 + 空格 + 数字，如 "000,00 0" → "000,000"
_BROKEN_NUM_COMMA = re.compile(r'(\d,\d{2})\s+(\d)')


def _fix_broken_numbers(text: str) -> str:
    """
    修复 PDF 软换行打断的数字。

    年报里长金额被拆成两行时，PyMuPDF 提取后中间会留空格，
    例如 "80,624,401.3 7"（本应是 80,624,401.37）。
    这里反复替换直到稳定（一个数字可能被多处打断，需多轮合并）。
    """
    prev = None
    while prev != text:
        prev = text
        text = _BROKEN_NUM_DECIMAL.sub(r'\1\2', text)
        text = _BROKEN_NUM_COMMA.sub(r'\1\2', text)
    return text


# ============================================================
# 数据结构定义
# ============================================================

@dataclass
class PageDocument:
    """
    一页 PDF 的结构化表示（与 v1 完全兼容）。

    这是整个 RAG 管道的最小数据单元——
    后续的切片、向量化、检索都基于这个结构。
    """
    page_num: int                          # 页码（从 0 开始）
    text: str                              # 清理后的正文文本
    tables: list[str] = field(default_factory=list)  # 表格文本列表（Markdown 格式）
    metadata: dict = field(default_factory=dict)     # 文件级 + 页面级元数据

    @property
    def full_text(self) -> str:
        """
        合并正文和表格文本。

        为什么需要这个？
        切片时希望把表格内容也纳入，避免表格数据被遗漏。
        表格用 Markdown 格式表示，LLM 能直接理解行列关系。
        """
        if not self.tables:
            return self.text
        table_section = "\n\n[本页表格数据]\n" + "\n\n".join(self.tables)
        return self.text + "\n\n" + table_section

    @property
    def is_empty(self) -> bool:
        """判断该页是否有有效内容"""
        return len(self.text.strip()) == 0 and len(self.tables) == 0

    @property
    def page_type(self) -> str:
        """页面类型：normal / toc / empty"""
        return self.metadata.get("page_type", "normal")


# ============================================================
# 辅助函数：几何计算
# ============================================================

def _bbox_overlap_ratio(bbox_a: tuple, bbox_b: tuple) -> float:
    """
    计算 bbox_a 与 bbox_b 的重叠面积占 bbox_a 面积的比例。

    用途：判断一个文字块是否落在表格区域内。
    如果重叠比例 > 50%，认为该文字块属于表格，从正文中排除。

    参数:
        bbox_a: (x0, y0, x1, y1) 文字块的边界框
        bbox_b: (x0, y0, x1, y1) 表格的边界框

    返回:
        重叠比例（0.0 ~ 1.0）
    """
    # 计算交集区域
    ix0 = max(bbox_a[0], bbox_b[0])
    iy0 = max(bbox_a[1], bbox_b[1])
    ix1 = min(bbox_a[2], bbox_b[2])
    iy1 = min(bbox_a[3], bbox_b[3])

    # 没有交集
    if ix0 >= ix1 or iy0 >= iy1:
        return 0.0

    intersection = (ix1 - ix0) * (iy1 - iy0)
    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])

    if area_a <= 0:
        return 0.0

    return intersection / area_a


# ============================================================
# PDF 加载器
# ============================================================

class PDFLoader:
    """
    年报 PDF 加载器（v2 版面感知版）。

    用法:
        loader = PDFLoader()

        # 加载单个文件
        pages = loader.load_pdf("path/to/report.pdf")

        # 加载目录下所有 PDF
        all_docs = loader.load_all()
    """

    def __init__(self, pdf_dir: Optional[str | Path] = None):
        """
        参数:
            pdf_dir: PDF 文件所在目录。默认用 config.py 里的 DATA_DIR。
        """
        self.pdf_dir = Path(pdf_dir) if pdf_dir else DATA_DIR

    # ----------------------------------------------------------
    # 公开方法（接口与 v1 完全一致）
    # ----------------------------------------------------------

    def load_pdf(self, file_path: str | Path) -> list[PageDocument]:
        """
        加载单个 PDF 文件，返回所有页面的 PageDocument 列表。

        v2 流程：
        1. 计算文件 SHA1（评测引用需要）
        2. 用 PyMuPDF "dict" 模式逐页提取带坐标的文本块
        3. 用 PyMuPDF find_tables() 逐页提取表格 → Markdown
        4. 检测并去除页眉页脚
        5. 排除表格区域的文字（避免重复）
        6. 按阅读顺序重组正文
        7. 检测页面类型（目录页 / 空白页 / 正常页）
        8. 封装成 PageDocument

        参数:
            file_path: PDF 文件路径

        返回:
            PageDocument 列表（每页一个）
        """
        file_path = Path(file_path)

        # --- 第 0 步：基本校验 ---
        if not file_path.exists():
            logger.error(f"文件不存在: {file_path}")
            return []

        if file_path.suffix.lower() != ".pdf":
            logger.warning(f"跳过非 PDF 文件: {file_path.name}")
            return []

        try:
            check_report_pdf(file_path)
        except (OSError, ValueError) as error:
            logger.warning("跳过 %s：%s", file_path.name, error)
            return []

        logger.info(f"开始加载: {file_path.name}")

        # --- 第 1 步：计算 SHA1 ---
        try:
            file_sha1 = compute_file_sha1(file_path)
        except Exception as e:
            logger.error(f"计算 SHA1 失败 [{file_path.name}]: {e}")
            return []

        # --- 第 2 步：打开 PDF ---
        try:
            doc = fitz.open(str(file_path))
        except Exception as e:
            logger.error(f"无法打开 PDF（可能已损坏）[{file_path.name}]: {e}")
            return []

        # 检查加密
        if doc.is_encrypted:
            if not doc.authenticate(""):
                logger.error(f"PDF 已加密且无法解锁: {file_path.name}")
                doc.close()
                return []

        total_pages = len(doc)

        # --- 第 3 步：构建文件级元数据 ---
        metadata = {
            "file_name": file_path.name,
            "file_path": str(file_path),
            "file_sha1": file_sha1,
            "company": self._extract_company_name(file_path.name),
            "total_pages": total_pages,
        }

        # --- 第 4 步：逐页提取（核心改进在这里）---
        documents: list[PageDocument] = []
        empty_count = 0
        toc_count = 0

        for page_idx in range(total_pages):
            page = doc[page_idx]

            try:
                text, tables, page_type = self._extract_page_layout(page)
            except Exception as e:
                logger.debug(f"第 {page_idx} 页提取失败: {e}")
                text, tables, page_type = "", [], "empty"

            # 清理文本
            text = clean_text(text)

            # 页面级元数据（在文件级基础上追加 page_type）
            page_meta = {**metadata, "page_type": page_type}

            doc_page = PageDocument(
                page_num=page_idx,
                text=text,
                tables=tables,
                metadata=page_meta,
            )
            documents.append(doc_page)

            if doc_page.is_empty:
                empty_count += 1
            if page_type == "toc":
                toc_count += 1

        doc.close()

        # --- 第 5 步：统计日志 ---
        non_empty = total_pages - empty_count
        logger.info(
            f"加载完成: {file_path.name} | "
            f"共 {total_pages} 页, 有效内容 {non_empty} 页, "
            f"空白页 {empty_count} 页, 目录页 {toc_count} 页"
        )

        if total_pages > 0 and empty_count > total_pages * 0.5:
            logger.warning(
                f"⚠️ {file_path.name} 超过一半页面无法提取文字，"
                f"可能是扫描版 PDF，后续需要 OCR 处理。"
            )

        return documents

    def load_all(self) -> dict[str, list[PageDocument]]:
        """
        加载 pdf_dir 下所有 PDF 文件。

        返回:
            字典 {文件名: [PageDocument, ...]}
        """
        if not self.pdf_dir.exists():
            logger.error(f"PDF 目录不存在: {self.pdf_dir}")
            return {}

        pdf_files = sorted(path for path in self.pdf_dir.iterdir() if path.suffix.lower() == ".pdf")
        if not pdf_files:
            logger.warning(f"目录下没有 PDF 文件: {self.pdf_dir}")
            return {}

        logger.info(f"发现 {len(pdf_files)} 个 PDF 文件，开始批量加载...")

        all_documents: dict[str, list[PageDocument]] = {}
        success_count = 0
        fail_count = 0

        for pdf_file in pdf_files:
            pages = self.load_pdf(pdf_file)
            if pages:
                all_documents[pdf_file.name] = pages
                success_count += 1
            else:
                fail_count += 1

        logger.info(
            f"批量加载完成: 成功 {success_count} 个, 失败 {fail_count} 个"
        )
        return all_documents

    # ----------------------------------------------------------
    # JSON 持久化（与 v1 格式完全兼容）
    # ----------------------------------------------------------

    def save_to_json(
        self,
        pages: list[PageDocument],
        output_dir: Optional[str | Path] = None,
    ) -> Path:
        """
        把一份 PDF 的解析结果保存为 JSON 文件。
        格式与 v1 完全兼容，下游模块无需修改。

        存储路径: data/processed/{文件SHA-1}.json
        """
        if not pages:
            raise ValueError("pages 为空，没有可保存的内容")

        output_dir = Path(output_dir) if output_dir else PROCESSED_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        metadata = pages[0].metadata
        company = metadata.get("company", "unknown")
        digest = metadata.get("file_sha1", "")
        if not re.fullmatch(r"[0-9a-f]{40}", digest):
            raise ValueError("页面缺少有效的 PDF 文件 SHA-1")
        output_path = output_dir / f"{digest}.json"

        data = {
            "parse_cache_version": PARSE_CACHE_VERSION,
            "file_name": metadata.get("file_name", ""),
            "file_sha1": metadata.get("file_sha1", ""),
            "company": company,
            "total_pages": metadata.get("total_pages", len(pages)),
            "pages": [
                {
                    "page_num": page.page_num,
                    "text": page.text,
                    "tables": page.tables,
                }
                for page in pages
            ],
        }

        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=output_dir, suffix=".tmp", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(data, temporary, ensure_ascii=False)
            temporary_path.replace(output_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        logger.info(
            f"已保存: {output_path.name} "
            f"({len(pages)} 页, {output_path.stat().st_size / 1024:.0f} KB)"
        )
        return output_path

    @staticmethod
    def load_from_json(json_path: str | Path) -> list[PageDocument]:
        """从 JSON 文件读回 PageDocument 列表（与 v1 一致）。"""
        json_path = Path(json_path)
        if not json_path.exists():
            logger.error(f"JSON 文件不存在: {json_path}")
            return []

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        metadata = {
            "file_name": data.get("file_name", ""),
            "file_sha1": data.get("file_sha1", ""),
            "company": data.get("company", ""),
            "total_pages": data.get("total_pages", 0),
        }

        documents: list[PageDocument] = []
        for page_data in data.get("pages", []):
            doc = PageDocument(
                page_num=page_data["page_num"],
                text=page_data["text"],
                tables=page_data.get("tables", []),
                metadata=metadata,
            )
            documents.append(doc)

        logger.info(f"从 JSON 加载: {json_path.name} ({len(documents)} 页)")
        return documents

    @staticmethod
    def load_all_from_json(
        processed_dir: Optional[str | Path] = None,
    ) -> dict[str, list[PageDocument]]:
        """从 processed 目录加载所有已解析的 JSON 文件。"""
        processed_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR

        if not processed_dir.exists():
            logger.warning(f"processed 目录不存在: {processed_dir}")
            return {}

        json_files = sorted(processed_dir.glob("*.json"))
        if not json_files:
            logger.warning(f"目录下没有 JSON 文件: {processed_dir}")
            return {}

        all_documents: dict[str, list[PageDocument]] = {}
        for json_file in json_files:
            pages = PDFLoader.load_from_json(json_file)
            if pages:
                all_documents[json_file.stem] = pages

        logger.info(f"批量加载 JSON: {len(all_documents)} 份文档")
        return all_documents

    def process_and_save_all(
        self,
        output_dir: Optional[str | Path] = None,
        force: bool = False,
    ) -> dict[str, Path]:
        """
        【一键操作】解析所有 PDF 并保存为 JSON。

        参数:
            output_dir: 输出目录
            force: 是否强制重新解析（默认跳过已存在的 JSON）
        """
        output_dir = Path(output_dir) if output_dir else PROCESSED_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        pdf_files = sorted(path for path in self.pdf_dir.glob("*") if path.suffix.lower() == ".pdf")
        if not pdf_files:
            logger.warning(f"没有找到 PDF 文件: {self.pdf_dir}")
            return {}

        logger.info(f"开始批量解析并保存（共 {len(pdf_files)} 份 PDF）...")
        saved: dict[str, Path] = {}
        skipped = 0

        for pdf_file in pdf_files:
            try:
                check_report_pdf(pdf_file)
                digest = compute_file_sha1(pdf_file)
            except (OSError, ValueError) as error:
                logger.warning("跳过 %s：%s", pdf_file.name, error)
                continue
            if digest in saved:
                continue
            expected_json = output_dir / f"{digest}.json"
            if not force and expected_json.is_file():
                try:
                    with expected_json.open(encoding="utf-8") as stream:
                        cached = json.load(stream)
                    if (
                        isinstance(cached, dict)
                        and cached.get("parse_cache_version") == PARSE_CACHE_VERSION
                        and cached.get("file_sha1") == digest
                    ):
                        logger.info("复用解析缓存: %s", expected_json.name)
                        saved[digest] = expected_json
                        skipped += 1
                        continue
                except (OSError, ValueError):
                    logger.warning("重新解析无法读取的缓存: %s", expected_json.name)

            pages = self.load_pdf(pdf_file)
            if not pages:
                continue
            saved[digest] = self.save_to_json(pages, output_dir)

        logger.info(
            f"批量处理完成: 新解析 {len(saved) - skipped} 份, "
            f"跳过 {skipped} 份（已存在）"
        )
        return saved

    # ----------------------------------------------------------
    # 内部方法：版面感知提取（v2 核心）
    # ----------------------------------------------------------

    def _extract_page_layout(self, page: fitz.Page) -> tuple[str, list[str], str]:
        """
        对单页执行版面感知提取。这是 v2 的核心方法。

        流程：
        1. 用 find_tables() 找到本页所有表格 → 转 Markdown
        2. 用 get_text("dict") 获取带坐标的文本块
        3. 过滤：去掉页眉页脚、去掉落在表格区域内的文字块
        4. 排序：按阅读顺序（从上到下、从左到右）
        5. 重组：把文本块拼成连续正文
        6. 判断页面类型

        参数:
            page: PyMuPDF 的 Page 对象

        返回:
            (正文文本, 表格Markdown列表, 页面类型)
        """
        page_height = page.rect.height
        page_width = page.rect.width

        # ── Step 1: 提取表格 ──
        # find_tables() 返回一个 TableFinder 对象
        # .tables 属性是 Table 对象的列表
        table_bboxes = []  # 记录表格区域，后面用来排除正文中的重复文字
        table_markdowns = []

        try:
            table_finder = page.find_tables()
            for table in table_finder.tables:
                md = self._table_to_markdown(table)
                if md:
                    table_markdowns.append(md)
                    table_bboxes.append(table.bbox)
        except Exception as e:
            # 表格提取失败不影响正文提取
            logger.debug(f"第 {page.number} 页表格提取失败: {e}")

        # ── Step 2: 获取带坐标的文本块 ──
        # get_text("dict") 返回的结构：
        # {
        #   "blocks": [
        #     {
        #       "type": 0,          # 0=文本块, 1=图片块
        #       "bbox": (x0,y0,x1,y1),  # 块的边界框坐标
        #       "lines": [          # 块内的行
        #         {
        #           "spans": [      # 行内的文字片段
        #             {"text": "...", "size": 12, "font": "...", ...}
        #           ]
        #         }
        #       ]
        #     }
        #   ]
        # }
        try:
            page_dict = page.get_text("dict")
        except Exception:
            return "", table_markdowns, "empty"

        # ── Step 3: 过滤文本块 ──
        valid_blocks = []
        for block in page_dict.get("blocks", []):
            # 跳过图片块（type=1）
            if block.get("type") != 0:
                continue

            block_bbox = block.get("bbox", (0, 0, 0, 0))

            # 提取块的纯文本（用于判断是否是页眉页脚）
            block_text = self._get_block_text(block).strip()
            if not block_text:
                continue

            # 过滤条件 A：页眉页脚
            if self._is_header_footer(block_text, block_bbox, page_height):
                continue

            # 过滤条件 B：落在表格区域内的文字块
            # （表格已经用 Markdown 单独提取了，正文里不需要重复）
            if self._is_in_table_area(block_bbox, table_bboxes):
                continue

            valid_blocks.append(block)

        # ── Step 4: 按阅读顺序排序 ──
        # 年报绝大多数是单栏排版，按 (y坐标, x坐标) 排序即可
        # 先按 y 分组（同一行的块 y 值接近），再按 x 排列
        valid_blocks.sort(key=lambda b: (
            round(b["bbox"][1] / 3) * 3,  # y 坐标按 3pt 精度分组
            b["bbox"][0],                  # 同一行内按 x 排序
        ))

        # ── Step 5: 重组正文 ──
        text = self._blocks_to_text(valid_blocks)

        # ── Step 6: 判断页面类型 ──
        page_type = self._detect_page_type(text, table_markdowns)

        return text, table_markdowns, page_type

    # ----------------------------------------------------------
    # 内部方法：文本块处理
    # ----------------------------------------------------------

    def _get_block_text(self, block: dict) -> str:
        """
        从一个 "dict" 模式的文本块中提取纯文本。

        一个块包含多行（lines），一行包含多个文字片段（spans）。
        把所有 span 的 text 拼起来就是这个块的完整文字。
        """
        parts = []
        for line in block.get("lines", []):
            line_text = ""
            for span in line.get("spans", []):
                line_text += span.get("text", "")
            if line_text.strip():
                parts.append(line_text.strip())
        return "\n".join(parts)

    def _is_header_footer(
        self,
        text: str,
        bbox: tuple,
        page_height: float,
    ) -> bool:
        """
        判断一个文本块是否是页眉或页脚。

        检测策略（分两层）：
        第一层：无条件过滤（不看位置）
           - 页码格式 "N / M"（如 "1 / 207"）在任何位置都是噪声
           - 纯数字页码 "12"（短数字单独成块，通常是页码）
        第二层：位置 + 内容双重判断
           - 必须在页面顶部 6% 或底部 10% 区域
           - 且内容匹配页眉模式

        为什么页码不看位置？
        年报 PDF 的页码位置不固定（有些在底部偏上），
        但 "N / M" 格式在任何位置都不可能是正文内容。

        参数:
            text: 块的文本内容
            bbox: 块的边界框 (x0, y0, x1, y1)
            page_height: 页面总高度（单位：点，A4 约 842pt）

        返回:
            True = 是页眉/页脚，应过滤
        """
        text = text.strip()

        # ── 第一层：无条件过滤（不看位置）──

        # 页码格式 "1 / 207"、"12 / 207"（在任何位置都是噪声）
        if re.match(r'^\d+\s*/\s*\d+$', text):
            return True

        # 极短文本（≤3字符）通常是格式残留（装饰线、孤立标点等）
        if len(text) <= 3:
            return True

        # ── 第二层：位置 + 内容判断 ──

        _, y0, _, y1 = bbox

        # 位置检查：顶部 6% 或底部 10%（底部放宽，页码位置不固定）
        in_top_zone = y0 < page_height * HEADER_ZONE_RATIO
        in_bottom_zone = y1 > page_height * FOOTER_ZONE_RATIO

        if not (in_top_zone or in_bottom_zone):
            return False

        # 年报页眉（含"年度报告"且较短）
        # 例如："狮头科技发展股份有限公司2025 年年度报告"
        if '年度报告' in text and len(text) < 60:
            return True

        # 纯数字页码 "12"、"207"（在底部区域）
        if in_bottom_zone and re.match(r'^\d{1,4}$', text):
            return True

        return False

    def _is_in_table_area(
        self,
        block_bbox: tuple,
        table_bboxes: list[tuple],
        threshold: float = 0.5,
    ) -> bool:
        """
        判断一个文字块是否落在某个表格区域内。

        如果文字块与任一表格的重叠面积超过 50%，
        认为它是表格的一部分，应该从正文中排除
        （表格内容已经用 Markdown 单独提取了）。

        参数:
            block_bbox: 文字块的边界框
            table_bboxes: 所有表格的边界框列表
            threshold: 重叠比例阈值（默认 0.5 = 50%）

        返回:
            True = 在表格区域内，应排除
        """
        for tb in table_bboxes:
            if _bbox_overlap_ratio(block_bbox, tb) > threshold:
                return True
        return False

    def _blocks_to_text(self, blocks: list[dict]) -> str:
        """
        把排序好的文本块列表重组为连续正文。

        重组规则：
        - 块与块之间：用双换行分隔（代表段落边界）
        - 块内的行：智能拼接
          - 如果一行以句号/问号/感叹号/分号结尾 → 换行（新句子）
          - 如果下一行以章节编号开头（一、/（一）/1.）→ 换行
          - 否则 → 直接拼接（同一句话被 PDF 排版断行了）

        为什么需要智能拼接？
        PDF 的 "行" 只是视觉上的换行（到达页面右边界就换行），
        不代表语义上的句子结束。如果不拼接，一句话会被拆成多行，
        影响后续切片和 embedding 的质量。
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

            # 智能拼接块内的行
            merged = lines_text[0]
            for i in range(1, len(lines_text)):
                current_line = lines_text[i]

                # 判断是否需要换行
                need_break = False

                # 条件 1：前一行以句末标点结束 → 新句子
                if merged and merged[-1] in '。！？；：':
                    need_break = True

                # 条件 2：当前行以章节编号开头 → 新段落/条目
                if _SECTION_MARKER.match(current_line):
                    need_break = True

                # 条件 3：前一行以半角句号结束（可能是列表项）
                if merged and merged[-1] == '.' and len(merged) < 80:
                    need_break = True

                if need_break:
                    merged += '\n' + current_line
                else:
                    # 同一句话的续行，直接拼接（不加空格，中文不需要）
                    merged += current_line

            paragraphs.append(merged)

        # 段落之间用双换行分隔
        result = "\n\n".join(paragraphs)
        # 修复数字被 PDF 软换行打断的问题（如 "80,624,401.3 7" → "80,624,401.37"）
        return _fix_broken_numbers(result)

    # ----------------------------------------------------------
    # 内部方法：表格处理
    # ----------------------------------------------------------

    def _table_to_markdown(self, table) -> str:
        """
        把 PyMuPDF 的 Table 对象转成 Markdown 格式的表格文本。

        为什么用 Markdown？
        - LLM 对 Markdown 表格的理解能力很强（训练数据中大量存在）
        - 保留了行和列的对应关系（"哪个数字是哪个指标"）
        - 比 v1 的 "A | B | C" 格式更规范，LLM 解析更准确

        示例输出：
            | 指标 | 2025年 | 2024年 |
            | --- | --- | --- |
            | 营业收入 | 116,812,722 | 109,906,188 |

        参数:
            table: PyMuPDF 的 Table 对象

        返回:
            Markdown 格式的表格字符串；无效表格返回空字符串
        """
        try:
            # extract() 返回 list[list[str|None]]（行 × 列）
            data = table.extract()
        except Exception:
            return ""

        if not data or not data[0]:
            return ""

        # 清洗每个单元格
        cleaned_rows = []
        for row in data:
            cells = []
            for cell in row:
                if cell is None:
                    cells.append("")
                else:
                    # 去掉单元格内的换行（合并单元格常有多行文字）
                    # 去掉多余空格
                    cell_text = str(cell).replace('\n', ' ').strip()
                    # 去掉首尾的竖线（避免干扰 Markdown 格式）
                    cell_text = cell_text.strip('|').strip()
                    cells.append(cell_text)
            # 跳过全空行
            if all(c == "" for c in cells):
                continue
            cleaned_rows.append(cells)

        if not cleaned_rows:
            return ""

        # 确保所有行的列数一致（有些行可能因为合并单元格少几列）
        max_cols = max(len(row) for row in cleaned_rows)
        if len(cleaned_rows) == 1 and sum(bool(cell) for cell in cleaned_rows[0]) >= 2:
            # 跨页续表可能只余一行。保留数据行，但不猜测上一页的列名。
            cleaned_rows.insert(0, [""] * max_cols)
        for row in cleaned_rows:
            while len(row) < max_cols:
                row.append("")

        # 构建 Markdown 表格
        # 第 1 行：表头
        header = "| " + " | ".join(cleaned_rows[0]) + " |"
        # 第 2 行：分隔线
        separator = "| " + " | ".join(["---"] * max_cols) + " |"
        # 第 3+ 行：数据行
        body_rows = [
            "| " + " | ".join(row) + " |"
            for row in cleaned_rows[1:]
        ]

        return "\n".join([header, separator] + body_rows)

    # ----------------------------------------------------------
    # 内部方法：页面类型检测
    # ----------------------------------------------------------

    def _detect_page_type(
        self,
        text: str,
        tables: list[str],
    ) -> str:
        """
        检测页面类型，用于下游过滤噪声页。

        类型：
        - "toc"：目录页（大量带省略号的行，或"目录"标题）
        - "empty"：空白页或几乎无内容的页面
        - "normal"：正常内容页

        为什么需要这个？
        目录页的文字（"第一节 释义......5"）如果混入切块，
        会干扰检索和生成。标记出来之后，切片模块可以选择跳过。

        参数:
            text: 页面正文
            tables: 页面表格列表

        返回:
            页面类型字符串
        """
        stripped = text.strip()

        # 空白页：正文不到 30 个字符且没有表格
        if len(stripped) < 30 and not tables:
            return "empty"

        # 目录页检测
        lines = stripped.split('\n')
        dot_leader_count = 0
        for line in lines:
            # 目录行的特征：含连续点号 "......" 或 "…………"
            if '......' in line or '…………' in line or line.count('.') >= 5:
                dot_leader_count += 1

        # 如果超过 3 行有目录特征，判定为目录页
        if dot_leader_count >= 3:
            return "toc"

        # 如果页面以"目录"开头且内容较短
        if stripped.startswith('目录') and len(stripped) < 2000:
            return "toc"

        return "normal"

    # ----------------------------------------------------------
    # 内部方法：工具函数
    # ----------------------------------------------------------

    def _extract_company_name(self, file_name: str) -> str:
        """
        从文件名中提取公司名。

        年报文件命名规律：
        - "华明装备：2025年年度报告.pdf"
        - "晶方科技：晶方科技2025年年度报告.pdf"
        - "龙大美食：2024年年度报告(更正后).pdf"

        规律：冒号（全角或半角）前面就是公司名。
        """
        match = re.match(r"^(.+?)[：:]", file_name)
        if match:
            return match.group(1).strip()
        return Path(file_name).stem


# ============================================================
# 便捷函数（模块级快捷方式）
# ============================================================

def load_single_pdf(file_path: str | Path) -> list[PageDocument]:
    """加载单个 PDF 的快捷函数"""
    loader = PDFLoader()
    return loader.load_pdf(file_path)


def load_all_pdfs(pdf_dir: Optional[str | Path] = None) -> dict[str, list[PageDocument]]:
    """加载所有 PDF 的快捷函数"""
    loader = PDFLoader(pdf_dir)
    return loader.load_all()


# ============================================================
# 直接运行时的测试代码
# ============================================================

if __name__ == "__main__":
    """
    直接运行本文件时的测试逻辑：
    加载第一份 PDF，打印关键页面的提取结果，方便对比 v1 和 v2 的质量差异。

    运行方式（在项目根目录下）：
        python -m src.pdf_loader.loader
    """
    print("=" * 60)
    print("PDF 加载器 v2 测试（版面感知版）")
    print("=" * 60)

    loader = PDFLoader()

    # 找到第一个 PDF 文件
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"❌ 在 {DATA_DIR} 下没有找到 PDF 文件")
        exit(1)

    test_file = pdf_files[0]
    print(f"\n测试文件: {test_file.name}")
    print("-" * 60)

    # 加载
    pages = loader.load_pdf(test_file)

    if not pages:
        print("❌ 加载失败")
        exit(1)

    # 打印前 10 页预览
    preview_count = min(10, len(pages))
    for i in range(preview_count):
        page = pages[i]
        print(f"\n{'─' * 50}")
        print(f"📄 第 {page.page_num} 页 | 类型: {page.page_type}")
        print(f"   文本长度: {len(page.text)} 字符")
        print(f"   表格数量: {len(page.tables)}")

        # 预览前 300 字符
        preview = truncate_text(page.text, 300)
        print(f"   内容预览:\n   {preview}")

        if page.tables:
            print(f"\n   📊 表格预览（第1个）:")
            table_preview = truncate_text(page.tables[0], 200)
            # 缩进打印
            for line in table_preview.split('\n'):
                print(f"   {line}")

    print(f"\n{'=' * 60}")
    print(f"✅ 测试完成: 共 {len(pages)} 页")
    print(f"   正常页面: {sum(1 for p in pages if p.page_type == 'normal')}")
    print(f"   目录页面: {sum(1 for p in pages if p.page_type == 'toc')}")
    print(f"   空白页面: {sum(1 for p in pages if p.page_type == 'empty')}")
    print(f"   有表格的页面: {sum(1 for p in pages if p.tables)}")
