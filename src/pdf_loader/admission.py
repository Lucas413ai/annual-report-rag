"""Inspect PDF text before admitting a file to the Chinese report collection."""

from functools import lru_cache
import logging
from pathlib import Path
import re
from threading import RLock

import pymupdf as fitz


_HAN = re.compile(r"[\u3400-\u9fff]")
_LATIN_WORD = re.compile(r"[A-Za-z]+")
PDF_LOCK = RLock()


def require_chinese_text(texts, *, minimum=30):
    """按整份报告判断，允许表格、证券代码和缩写单独出现在某些页。"""
    han = latin_words = 0
    for text in texts:
        han += len(_HAN.findall(text))
        latin_words += len(_LATIN_WORD.findall(text))
    if han < minimum or han < latin_words:
        raise ValueError("请提供以中文为主、可选取正文的年报 PDF。扫描件需先做 OCR。")


def require_chinese_report(document: fitz.Document) -> None:
    """Check the cover and distributed pages for a primarily Chinese text layer."""
    if not document.is_pdf or document.is_encrypted or not document.page_count:
        raise ValueError("请提供未加密且可读取的 PDF。")
    page_count = document.page_count
    sampled_pages = set(range(min(4, page_count)))
    sampled_pages.update((page_count - 1) * step // 10 for step in range(1, 11))
    require_chinese_text(document[i].get_text() for i in sorted(sampled_pages))


@lru_cache(maxsize=256)
def _report_error(path: Path, size: int, modified_ns: int) -> str | None:
    try:
        with PDF_LOCK, fitz.open(path) as document:
            require_chinese_report(document)
    except (OSError, RuntimeError, ValueError) as error:
        return str(error)
    return None


def check_report_pdf(path: Path) -> None:
    """Validate an existing file, rechecking it when its size or timestamp changes."""
    stat = path.stat()
    error = _report_error(path, stat.st_size, stat.st_mtime_ns)
    if error is not None:
        raise ValueError(error)


def chinese_report_files(directory: Path) -> dict[str, str]:
    """只以当前目录中校验通过的 PDF 建立缓存白名单。"""
    from src.utils.helpers import compute_file_sha1

    active = {}
    for path in sorted(p for p in directory.glob("*") if p.suffix.lower() == ".pdf"):
        try:
            check_report_pdf(path)
            active[compute_file_sha1(path)] = path.name
        except (OSError, ValueError) as error:
            logging.getLogger(__name__).warning("跳过 %s：%s", path.name, error)
    if not active:
        raise ValueError(f"在 {directory} 没有找到可索引的中文年报 PDF。")
    return active
