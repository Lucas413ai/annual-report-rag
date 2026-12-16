"""On-demand consolidated profit checks for Chinese two-period income statements."""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from functools import lru_cache
from hashlib import sha1
from pathlib import Path
import re
from unicodedata import normalize

from src.pdf_loader.admission import PDF_LOCK
from .store import Fact


# Require both labeled columns, RMB yuan, and the beginning of a consolidated statement.
# This deliberately excludes parent-only income statements and fund/custody statements.
_HEADER = re.compile(
    r"合并利润表(?:(\d{4})年1[—\-至]12月)?单位:元(?:币种:人民币)?项目(?:附注)?"
    r"(\d{4})年度(\d{4})年度一、营业总收入"
)
_MONEY = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}"
_PAIR = rf"({_MONEY})({_MONEY})"
_LABEL = r"(?:\([^()]{1,20}\))?"
_PROFIT = re.compile(rf"(五、净利润{_LABEL}){_PAIR}")
_ATTRIBUTION = re.compile(
    rf"按所有权归属分类1\.归属于母公司股东的净利润{_LABEL}{_PAIR}"
    rf"2\.少数股东损益{_LABEL}(?:{_PAIR})?六、其他综合收益"
)


def _pair(values):
    return tuple(Decimal(v.replace(",", "")) for v in values)


def _verify(pages, year):
    for index, page in enumerate(pages):
        header = _HEADER.search(page)
        if not header or header[1] not in (None, str(year)) or header.groups()[1:] != (str(year), str(year - 1)):
            continue
        block = [page[header.end():], *pages[index + 1:index + 4]]
        statement = "".join(block).split("母公司利润表", 1)[0]
        total = _PROFIT.search(statement)
        split = _ATTRIBUTION.search(statement)
        if not total or not split or split.start() < total.end():
            continue
        amounts = _pair(total.groups()[1:])
        parent = _pair(split.groups()[:2])
        minority = _pair(split.groups()[2:]) if split[3] else (Decimal(0), Decimal(0))
        # A blank minority row is usable only when the reported totals already agree exactly.
        if any(amounts[i] != parent[i] + minority[i] for i in (0, 1)):
            continue
        offset = 0
        for delta, text in enumerate(block):
            if offset <= total.start() and total.end() <= offset + len(text):
                row = f"单位：元；{year}年度 | {year-1}年度\n{total[1]} | {total[2]} | {total[3]}"
                return index + delta, amounts, parent, row
            offset += len(text)
    return None


@lru_cache(maxsize=32)
def _read(path, digest, year):
    import pymupdf

    content = path.read_bytes()
    if sha1(content).hexdigest() != digest:
        return None
    with PDF_LOCK, pymupdf.open(stream=content, filetype="pdf") as doc:
        pages = [re.sub(r"\s+", "", normalize("NFKC", page.get_text())) for page in doc]
    return _verify(pages, year)


def consolidated_profit(path: Path, parent: Fact) -> Fact | None:
    """Anchor the edition and cross-check its parent profit against the existing audited row."""
    offset = parent.report_year - parent.year
    if parent.is_summary or offset not in (0, 1) or parent.metric != "归母净利润":
        return None
    checked = _read(path, parent.pdf_sha1, parent.report_year)
    if not checked:
        return None
    page, totals, parents, row = checked
    if parent.value != parents[offset]:
        return None
    return replace(parent, metric="合并净利润", label="净利润", value=totals[offset],
                   page_index=page, evidence=row)
