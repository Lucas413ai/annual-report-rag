"""Financial fact extraction, source integrity, and incremental replacement."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha1
from itertools import product
from pathlib import Path

import pymupdf
import pytest

from src.config import PROJECT_ROOT
from src.finance.store import FinanceStore, METRICS, _rows


def _pdf(path: Path, *, company="样例股份", year=2025, amount=120):
    lines = [
        f"{company}{year}年年度报告",
        f"公司简称：{company}",
        "本公司主要业务为电子设备制造，详细财务报表见本报告财务信息部分。",
        "主要会计数据和财务指标", "单位：元", "币种：人民币",
        f"{year}年", f"{year - 1}年", "本年比上年增减", f"{year - 2}年",
        "营业收入", f"{amount}.00", "100.00", f"{amount - 100}%", "89.00",
    ]
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 40), "\n".join(lines), fontname="china-s", fontsize=10)
        path.write_bytes(pdf.tobytes())


def _table():
    return [
        "主要会计数据", "单位：元", "币种：人民币", "2025年", "2024年",
        "本期比上年同", "期增减（%）", "2023年",
    ]


def test_columns_adjustments_unit_and_negative_amounts():
    table = _table()
    table[1] = "单位：万元"
    table += [
        "调整前", "调整后", "调整后", "调整前", "调整后",
        "归属于上市公司股东", "的净利润", "(1,234.56)", "15.5", "−2.03", "不适用", "44", "43",
    ]
    results = list(_rows([table], 2025))
    assert [(r[0], r[1], Decimal(r[2]), r[6]) for r in results] == [
        (2025, "归母净利润", Decimal("-12345600"), False),
        (2024, "归母净利润", Decimal("-20300"), True),
        (2023, "归母净利润", Decimal("430000"), True),
    ]
    assert all("调整后" in r[4] and "万元" in r[4] for r in results)


@pytest.mark.parametrize("row", [
    ["120", "100", "89"],                       # missing change column
    ["1,20.0", "100", "20%", "89"],            # malformed separator
    ["120", "100", "20%", "89", "88"],          # extra amount
    ["120", "100", "21.00%", "89"],             # another cell's YoY
    ["120", "100", "20%", "89%"],               # growth in a money column
    ["120", "-", "20%", "89"],                  # missing base
    ["调整前", "调整后", "120", "100", "20%", "89"],  # unclear adjustments
])
def test_reject_incomplete_or_shifted_rows(row):
    table = _table() + ["营业收入"] + row
    assert not list(_rows([table], 2025))


@pytest.mark.parametrize("index,replacement", [
    (1, "单位：美元"), (1, ""), (2, "币种：美元"),
    (3, "2026年"), (4, "2023年"), (7, "2024年"),
])
def test_reject_wrong_currency_unit_and_year(index, replacement):
    table = _table() + ["营业收入", "120", "100", "20%", "89"]
    table[index] = replacement
    assert not list(_rows([table], 2025))


def test_quarters_and_other_revenue_rows_are_not_annual_revenue():
    table = _table() + [
        "营业收入", "120", "100", "20%", "89",
        "扣除与主营业务无关", "的收入后的", "营业收入", "108", "90", "20%", "87",
        "分季度主要会计数据", "营业收入", "66", "55", "20%", "77",
    ]
    assert [r[2] for r in _rows([table], 2025)] == ["120", "100", "89"]


def test_incremental_refresh_rejection_and_deletion(tmp_path):
    pdf = tmp_path / "样例股份：2025年年度报告.PDF"
    store = FinanceStore(tmp_path / "核对数据库.sqlite3")
    assert not store.companies()
    assert not store.lookup("样例股份", 2024, "营业收入")
    assert not store.path.exists()
    _pdf(pdf)
    assert store.sync(tmp_path)["facts"] == 3
    fact = store.lookup("样例股份", 2025, "营业收入")
    assert fact.pdf_sha1 == sha1(pdf.read_bytes()).hexdigest()
    assert fact.value == Decimal("120")
    previous = store.path.stat().st_mtime_ns
    assert store.sync(tmp_path)["unchanged"] == 1
    assert store.path.stat().st_mtime_ns == previous
    _pdf(pdf, amount=165)
    assert store.sync(tmp_path)["indexed"] == 1
    changed = store.lookup("样例股份", 2025, "营业收入")
    assert changed.value == 165 and changed.pdf_sha1 != fact.pdf_sha1
    _pdf(pdf, company="样例股份二")
    result = store.sync(tmp_path)
    assert result["removed"] == 1 and pdf.name in result["rejected"]
    assert not store.companies() and result["facts"] == 0
    _pdf(pdf)
    assert store.sync(tmp_path)["indexed"] == 1
    pdf.unlink()
    result = store.sync(tmp_path)
    assert result["removed"] == 1 and result["facts"] == 0


def test_distinct_vintages_and_concurrent_readers(tmp_path):
    store = FinanceStore(tmp_path / "finance.sqlite3")
    _pdf(tmp_path / "样例股份：2025年年度报告.pdf")
    _pdf(tmp_path / "样例股份：2024年年度报告.pdf", year=2024, amount=130)
    assert store.sync(tmp_path)["facts"] == 6
    assert store.years("样例股份") == [2025, 2024, 2023, 2022]
    assert store.years("样例股份", 2024) == [2024, 2023, 2022]
    assert not store.lookup("样例股份", 2025, "营业收入", 2024)
    assert not store.lookup("样例", 2024, "营业收入")
    assert not store.lookup("样例股份", 2024, "其它收入")
    with ThreadPoolExecutor(max_workers=4) as pool:
        amounts = list(pool.map(lambda y: store.lookup("样例股份", 2024, "营业收入", y).value,
                                [None, 2024] * 10))
    assert amounts == [Decimal(100), Decimal(130)] * 10
    _pdf(tmp_path / "样例股份：2024年年度报告（更正）.pdf", year=2024, amount=150)
    store.sync(tmp_path)
    assert store.lookup("样例股份", 2024, "营业收入", 2024) is None


def test_document_language_and_title_admission(tmp_path):
    store = FinanceStore(tmp_path / "finance.sqlite3")
    _pdf(tmp_path / "样例股份：2024年年度报告.pdf", year=2025)
    (tmp_path / "损坏：2025年年度报告.pdf").write_bytes(b"bad-pdf")
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((20, 20), "2025 2024 2023")
        pdf.save(tmp_path / "无正文：2025年年度报告.pdf")
    result = store.sync(tmp_path)
    assert result["facts"] == 0 and len(result["rejected"]) == 3


def test_actual_reports_source_pages_and_columns(tmp_path):
    store = FinanceStore(tmp_path / "finance.sqlite3")
    folder = PROJECT_ROOT / "data" / "raw_pdfs"
    # Use copies so additional private reports cannot change these expectations.
    for name in [
        "晶方科技：晶方科技2025年年度报告.pdf", "狮头股份：2025年年度报告.pdf",
        "陕国投Ａ：2025年年度报告.pdf", "指南针：2025年年度报告.pdf", "威胜信息：2025年年度报告.pdf",
        "华明装备：2025年年度报告.pdf", "天顺股份：2025年年度报告.pdf", "德明利：2025年年度报告.pdf",
        "横店影视：横店影视股份有限公司2025年年度报告.pdf", "顺络电子：2025年年度报告.pdf",
        "龙大美食：2024年年度报告(更正后).pdf",
    ]:
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    assert store.sync(tmp_path)["facts"] == 11 * 3 * len(METRICS)
    # Independently inspect word coordinates instead of trusting the text
    # stream ordering. A repeated amount can also appear in a second table.
    for company in store.companies():
        years = store.years(company)
        report = store.lookup(company, years[0], "营业收入")
        with pymupdf.open(tmp_path / report.file_name) as doc:
            for metric in METRICS:
                facts = [store.lookup(company, year, metric) for year in years]
                assert len({f.page_index for f in facts}) == 1
                words = doc[facts[0].page_index].get_text("words")
                candidates = [[w for w in words if w[4] == f"{f.value:,.2f}"] for f in facts]
                assert any(
                    a[0] < b[0] < c[0] and max(a[1], b[1], c[1]) - min(a[1], b[1], c[1]) < 8
                    for a, b, c in product(*candidates)
                ), (company, metric)
    fact = store.lookup("晶方科技", 2024, "总资产", 2025)
    assert (fact.page_index, fact.value) == (6, Decimal("4748335144.33"))
    assert "4,748,335,144.33" in fact.evidence
    assert store.lookup("狮头股份", 2025, "营业收入").value == Decimal("440312894.88")
    assert store.lookup("指南针", 2025, "营业收入").label == "营业总收入"
    assert store.lookup("威胜信息", 2025, "总资产").is_summary
    fact = store.lookup("陕国投a", 2025, "经营现金流净额")
    assert (fact.page_index, fact.value) == (8, Decimal("-879487928.37"))
