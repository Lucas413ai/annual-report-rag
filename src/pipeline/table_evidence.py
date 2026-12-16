"""Find candidate rows for frequently requested disclosures in the report front matter."""

from collections import defaultdict
import re
from unicodedata import normalize


SUMMARY_MAX_PAGE = 30
# Annual report tables can span pages and lose the heading on continuation
# pages. A row label with a value is stronger evidence than the heading alone.
_CATEGORIES = (
    (r"股票代码|证券代码", r"股票代码|证券代码"),
    (r"营业总收入|营业\(总\)收入|营业收入|营收", r"营业总?收入"),
    (r"净利润|归母利润|归母净利", r"净利|归属于上市公司股东"),
    (r"总资产|资产总额|资产总计", r"总资产|资产总额|资产总计"),
    (r"净资产(?!收益率)", r"净资产|归属于上市公司股东的净资"),
    (r"经营(?:活动产生的|活动)?现金流", r"经营活动产生的现金流"),
    (r"每股收益", r"每股收益"),
    (r"净资产收益率", r"净资产收益率"),
    (r"利润总额", r"利润总额"),
)
_TOPIC = re.compile(r"季度|半年|风险|成因|原因|为何|为什么|分地区|分行业|分产品|前五|客户|供应商|研发")
_AMOUNT = re.compile(r"\d{1,3},\d{3}|\d+\.\d+")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}年")
_TICKER = re.compile(r"(?<!\d)\d{6}(?!\d)")


class TableEvidence:
    """Small, read-only lookup built once per index from its actual parent blocks."""

    def __init__(self, parents):
        self._tables = defaultdict(list)
        for parent_id, block in parents.items():
            if min(block.get("page_nums") or [999]) >= SUMMARY_MAX_PAGE:
                continue
            text = "".join(normalize("NFKC", block["text"]).split())
            if "|" not in text:
                continue
            if (("股票代码" in text or "证券代码" in text) and _TICKER.search(text)
                    and re.search(r"股票简称|公司股票简况|股票上市", text)):
                self._tables[block["company"]].append((parent_id, block, text, 3, True))
                continue
            if not _AMOUNT.search(text):
                continue
            years = len(set(_YEAR.findall(text)))
            if years < 2 and re.search(r"第[一二三四]季度|1-3月份", text):
                continue
            main_table = ("主要会计数据" in text or "主要财务指标" in text
                          or ("归属于上市公司股东" in text and "营业收入" in text))
            if main_table or years >= 2 or re.search(r"\|(?:总资产|资产总额|资产总计)\|", text):
                self._tables[block["company"]].append(
                    (parent_id, block, text, 2 * int(main_table) + int(years >= 3), False)
                )

    def select(self, query, company, report_ids):
        query = "".join(normalize("NFKC", query).split())
        if _TOPIC.search(query):
            return []
        labels = [label for trigger, label in _CATEGORIES if re.search(trigger, query)]
        if not labels:
            return []
        candidates = []
        requested_years = set(_YEAR.findall(query))
        for pid, block, text, priority, ticker in self._tables.get(company, ()):
            if report_ids is not None and block["file_sha1"] not in report_ids:
                continue
            hits = sum(bool(re.search(label, text)) for label in labels)
            if hits and ticker == (_CATEGORIES[0][1] in labels):
                years = len(set(_YEAR.findall(text)) & requested_years)
                candidates.append(((hits, years, priority), pid, block))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [(pid, block) for _, pid, block in candidates[:2]]
