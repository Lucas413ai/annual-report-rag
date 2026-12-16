"""Extract traceable annual accounts and maintain a local read-only query surface.

Read the first three-year 主要会计数据 table, never generic occurrences of a
metric or the quarterly table. Amounts keep their original precision. Report
year (which PDF) and value year (which column) are deliberately independent.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal, localcontext
from hashlib import sha1
from pathlib import Path
import re
import sqlite3
from unicodedata import normalize

from src.config import INDEX_DIR


@dataclass(frozen=True)
class Fact:
    company: str
    year: int
    metric: str
    value: Decimal
    report_year: int
    file_name: str
    pdf_sha1: str
    page_index: int
    evidence: str
    label: str
    adjusted: bool
    is_summary: bool
    unit: str = "元"


_LABELS = {
    "营业收入": "营业收入",
    "营业总收入": "营业收入",
    "归属于上市公司股东的净利润": "归母净利润",
    "归属于母公司股东的净利润": "归母净利润",
    "归属于上市公司股东的扣除非经常性损益的净利润": "扣非归母净利润",
    "归属于上市公司股东的扣除非经常性损益后的净利润": "扣非归母净利润",
    "经营活动产生的现金流量净额": "经营现金流净额",
    "总资产": "总资产",
    "资产总额": "总资产",
    "资产总计": "总资产",
    "归属于上市公司股东的净资产": "归母净资产",
    "归属于母公司股东的净资产": "归母净资产",
}
METRICS = tuple(dict.fromkeys(_LABELS.values()))
_SCALE = {"元": 1, "千元": 1_000, "万元": 10_000, "百万元": 1_000_000, "亿元": 100_000_000}
_TITLE = re.compile(r"(?<!\d)((?:19|20)\d{2})年(?:年)?度报告(摘要)?")
_HEADER = re.compile(r"(\d{4})年(末?)(\d{4})年\2本[期年]末?比上年(?:同期)?末?增减(?:\(%\))?(\d{4})年\2")
_STOP = re.compile(r"主要财务指标$|季度|境内外会计准则|公司最近三个会计年度|管理层讨论与分析|非经常性损益项目")
_AMOUNT = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_YEAR_COLUMN = re.compile(r"\d{4}年末?")
_MISSING = frozenset({"不适用", "-", "--", "—", "–", "/"})
_UNIT = re.compile(r"\((?:人民币)?(百万元|[千万亿]?元)\)$")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    file_name TEXT PRIMARY KEY, pdf_sha1 TEXT NOT NULL, company TEXT NOT NULL,
    company_key TEXT NOT NULL, report_year INTEGER NOT NULL, is_summary INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS by_company ON reports(company_key, report_year);
CREATE TABLE IF NOT EXISTS facts (
    file_name TEXT NOT NULL REFERENCES reports(file_name) ON DELETE CASCADE,
    year INTEGER NOT NULL, metric TEXT NOT NULL, amount TEXT NOT NULL,
    page_index INTEGER NOT NULL, evidence TEXT NOT NULL, label TEXT NOT NULL,
    adjusted INTEGER NOT NULL, PRIMARY KEY (file_name, year, metric)
);
"""
# Bump when changing extraction rules to re-parse unmodified files on next sync.
_VERSION = 2


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", normalize("NFKC", s)).replace("−", "-")


def _number(cell: str) -> Decimal | None:
    if cell.startswith("(") and cell.endswith(")"):
        cell = "-" + cell[1:-1]
    if len(cell) <= 32 and _AMOUNT.fullmatch(cell):
        return Decimal(cell.replace(",", ""))
    return None


def _header(lines: list[str], index: int, year: int) -> tuple[int, bool] | None:
    """Accept only explicit descending years with a distinct YoY column."""
    header = ""
    for end in range(index, min(len(lines), index + 10)):
        header += lines[end]
        match = _HEADER.fullmatch(header)
        if not match:
            continue
        if tuple(map(int, match.group(1, 3, 4))) != (year, year - 1, year - 2):
            return None
        end += 1
        qualifiers = ""
        while end < len(lines) and re.fullmatch(r"(?:调整[前后])+", lines[end]):
            qualifiers += lines[end]
            end += 1
        if qualifiers not in ("", "调整前调整后调整前调整后", "调整前调整后调整后调整前调整后"):
            return None
        return end, bool(qualifiers)
    return None


def _values(cells: list[str], adjusted: bool, unit: str) -> list[Decimal] | None:
    """Read current, previous and prior year. Never interpret YoY as money."""
    if len(cells) != (6 if adjusted else 4):
        return None
    change_index = 3 if adjusted else 2
    change = cells[change_index]
    reported = _number(change.removesuffix("%"))
    if change not in _MISSING and reported is None:
        return None
    amounts = []
    with localcontext() as ctx:
        ctx.prec = 48
        for i, cell in enumerate(cells):
            if i == change_index:
                continue
            value = _number(cell)
            if value is None:
                return None
            if not adjusted or i in (0, 2, 5):
                amounts.append(value * _SCALE[unit])
        if reported is not None and unit == "元":
            # A shifted column or dropped minus sign can still look like money.
            # Compare against the printed percentage at its own precision.
            current, previous, _ = amounts
            if not previous:
                return None
            inferred = (current - previous) * 100 / abs(previous)
            if abs(inferred - reported) > Decimal("0.5").scaleb(reported.as_tuple().exponent):
                return None
    return amounts


def _rows(pages: list[list[str]], year: int):
    """Allow a continuation page, carrying the actual unit and header forward."""
    start = None
    table_unit = None
    for page_index, raw in enumerate(pages):
        if start is not None and page_index > start + 1:
            break
        lines = [_compact(line) for line in raw]
        i = end = 0
        while i < len(lines):
            line = lines[i]
            if start is not None and _STOP.search(line):
                return
            if _YEAR_COLUMN.fullmatch(line):
                header = _header(lines, i, year)
                if not header:
                    if start is not None:
                        return
                    i += 1
                    continue
                if start is None:
                    preceding = "".join(lines[max(0, i - 14):i])
                    if "主要会计数据" not in preceding:
                        i += 1
                        continue
                    context = preceding.split("主要会计数据和财务指标")[-1]
                    if re.search(r"币种:(?!人民币)|单位:(?!人民币|百万元|[千万亿]?元)", context):
                        return
                    unit = re.search(r"单位:(?:人民币)?(百万元|[千万亿]?元)", context)
                    table_unit = unit[1] if unit else None
                    start = page_index
                end, adjusted = header
                heading = " | ".join(raw[i:end])
                i = end
                continue
            if start is None:
                i += 1
                continue

            # Start only at a row boundary. In particular do not mistake a
            # wrapped "...扣除...后的 / 营业收入" row for the main revenue line.
            if not (i == end or i == 0 or re.fullmatch(r"\d+/\d+", lines[i - 1])
                    or _number(lines[i - 1].removesuffix("%")) is not None):
                i += 1
                continue
            first = i
            while i < len(lines) and i - first < 6:
                if _number(lines[i]) is not None or lines[i] in _MISSING:
                    break
                if _YEAR_COLUMN.fullmatch(lines[i]) or _STOP.search(lines[i]):
                    break
                i += 1
            label = "".join(lines[first:i])
            unit_match = _UNIT.search(label)
            unit = unit_match[1] if unit_match else table_unit
            label = _UNIT.sub("", label)
            metric = _LABELS.get(label)
            if not metric or not unit:
                i = first + 1
                continue
            first_value = i
            while i < len(lines) and (lines[i] in _MISSING or _number(lines[i].removesuffix("%")) is not None):
                i += 1
            amounts = _values(lines[first_value:i], adjusted, unit)
            if amounts:
                evidence = f"单位：{unit}；{heading}\n" + " | ".join(raw[first:i])
                for offset, value in enumerate(amounts):
                    yield year - offset, metric, str(value), page_index, evidence, label, bool(offset and adjusted)


def _extract(content: bytes, path: Path):
    import pymupdf
    from src.pdf_loader.admission import PDF_LOCK, require_chinese_report

    with PDF_LOCK, pymupdf.open(stream=content, filetype="pdf") as doc:
        require_chinese_report(doc)
        pages = [
            [s.strip() for s in doc[i].get_text().splitlines() if s.strip()]
            for i in range(min(len(doc), 32))
        ]
    cover = _compact(" ".join(s for page in pages[:2] for s in page))
    titles = _TITLE.findall(cover)
    if not titles or len({year for year, _ in titles}) != 1:
        raise ValueError("未在封面找到年报标题")
    year = int(titles[0][0])
    company, _, name = normalize("NFKC", path.stem).partition(":")
    named_years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", name))
    if not name or not company or named_years != {str(year)}:
        raise ValueError("请按“公司简称：2025年年度报告.pdf”命名，年份须与封面相符")
    key = _compact(company).casefold()
    lines = [_compact(s).casefold() for page in pages for s in page]
    # Match a complete short name, never a prefix of a similarly named company.
    disclosed = {s.partition(":")[2] for s in lines if s.startswith(("公司简称:", "证券简称:", "股票简称:"))}
    disclosed.update(lines[i + 1] for i, s in enumerate(lines[:-2])
                     if s in ("股票简称", "证券简称") and lines[i + 2] in ("股票代码", "证券代码"))
    if not key or key not in disclosed:
        raise ValueError("文件名与公司简称未核对成功")
    company = re.split(r"[：:]", path.stem, 1)[0].strip()
    rows = {}
    for row in _rows(pages, year):
        identity = row[:2]
        if identity in rows and rows[identity] != row:
            rows[identity] = None
        else:
            rows[identity] = row
    facts = [row for row in rows.values() if row is not None]
    if not facts:
        raise ValueError("未识别可核对的三年主要会计数据表")
    return (company, key, year, any(summary for _, summary in titles)), facts


class FinanceStore:
    """One SQLite transaction per directory sync. Readers see complete snapshots."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path or INDEX_DIR / "finance.sqlite3").resolve()

    def sync(self, pdf_dir: Path) -> dict:
        """Refresh changed PDFs and remove missing or rejected files atomically."""
        directory = Path(pdf_dir).resolve(strict=True)
        paths = sorted(p for p in directory.iterdir()
                       if p.suffix.casefold() == ".pdf" and not p.is_symlink() and p.is_file())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stats = {"indexed": 0, "unchanged": 0, "removed": 0, "rejected": {}}
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(_SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > _VERSION:
                raise ValueError("财务库版本较新，请升级程序")
            old = dict(db.execute("SELECT file_name, pdf_sha1 FROM reports"))
            for path in paths:
                content = path.read_bytes()
                digest = sha1(content).hexdigest()
                if version == _VERSION and old.get(path.name) == digest:
                    stats["unchanged"] += 1
                    old.pop(path.name)
                    continue
                try:
                    meta, facts = _extract(content, path)
                except (ValueError, RuntimeError) as error:
                    stats["rejected"][path.name] = str(error)
                    continue
                old.pop(path.name, None)
                db.execute("DELETE FROM reports WHERE file_name=?", (path.name,))
                db.execute("INSERT INTO reports VALUES (?,?,?,?,?,?)", (path.name, digest, *meta))
                db.executemany("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?)",
                               [(path.name, *row) for row in facts])
                stats["indexed"] += 1
            stats["removed"] = len(old)
            db.executemany("DELETE FROM reports WHERE file_name=?", [(name,) for name in old])
            if version != _VERSION:
                db.execute(f"PRAGMA user_version={_VERSION}")
            stats["reports"] = db.execute("SELECT count(*) FROM reports").fetchone()[0]
            stats["facts"] = db.execute("SELECT count(*) FROM facts").fetchone()[0]
        return stats

    def _read(self, sql: str, params=()):
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            if db.execute("PRAGMA user_version").fetchone()[0] != _VERSION:
                return []
            return db.execute(sql, params).fetchall()

    def companies(self) -> list[str]:
        return [row[0] for row in self._read("SELECT DISTINCT company FROM reports ORDER BY company")]

    def years(self, company: str, report_year: int | None = None) -> list[int]:
        rows = self._read("""
            SELECT DISTINCT year FROM reports JOIN facts USING(file_name)
            WHERE company_key=? AND (? IS NULL OR report_year=?) ORDER BY year DESC
        """, (_compact(company).casefold(), report_year, report_year))
        return [row[0] for row in rows]

    def lookup(self, company: str, year: int, metric: str, report_year: int | None = None) -> Fact | None:
        """Latest disclosure by default. Conflicts at the same vintage are ambiguous."""
        rows = self._read("""
            SELECT * FROM reports JOIN facts USING(file_name)
            WHERE company_key=? AND year=? AND metric=? AND (? IS NULL OR report_year=?)
            ORDER BY report_year DESC, is_summary, file_name
        """, (_compact(company).casefold(), year, _LABELS.get(metric, metric), report_year, report_year))
        if not rows:
            return None
        row = rows[0]
        value = Decimal(row["amount"])
        if any(r["report_year"] == row["report_year"] and Decimal(r["amount"]) != value for r in rows):
            return None
        return Fact(
            company=row["company"], year=row["year"], metric=row["metric"], value=value,
            report_year=row["report_year"], file_name=row["file_name"], pdf_sha1=row["pdf_sha1"],
            page_index=row["page_index"], evidence=row["evidence"], label=row["label"],
            adjusted=bool(row["adjusted"]), is_summary=bool(row["is_summary"]),
        )
