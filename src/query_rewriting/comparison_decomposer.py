"""Build one retrieval query per company for supported Chinese comparisons."""

import re
from unicodedata import normalize

from src.utils.report_metadata import split_report_year


_COMPARISON = re.compile(r"谁的|哪家|哪一|比较|对比|相比|相差|差额|高于|低于|分别|更高|更低")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_METRIC_RULES = (
    (r"营业总收入", "营业总收入"),
    (r"营业\(总\)收入|营业收入|营收", "营业收入"),
    (r"归属于(?:上市公司|母公司)股东的净利润|归母净利润", "归母净利润"),
    (r"净利润", "净利润"),
    (r"总资产|资产总计|资产总额", "总资产"),
    (r"净资产", "净资产"),
    (r"经营活动产生的现金流量净额|经营现金流(?:量净额)?", "经营现金流"),
    (r"研发投入", "研发投入"),
    (r"基本每股收益|每股收益", "每股收益"),
    (r"利润总额", "利润总额"),
)
_METRIC = re.compile("|".join(f"(?P<m{i}>{pattern})" for i, (pattern, _) in enumerate(_METRIC_RULES)))


def _company_mentions(question: str, inventory) -> list[tuple[int, int, str]]:
    matches = []
    for company in inventory:
        label = normalize("NFKC", company).casefold()
        aliases = [label]
        if label.endswith("a") and len(label) > 2 and "\u3400" <= label[-2] <= "\u9fff":
            aliases.append(label[:-1])
        for alias in aliases:
            position = question.find(alias)
            if alias and position >= 0:
                matches.append((position, position + len(alias), company))
                break

    companies = []
    end = 0
    for start, stop, company in sorted(matches, key=lambda hit: (hit[0], -hit[1], hit[2])):
        if start >= end:
            companies.append((start, stop, company))
            end = stop
    return companies


class ComparisonDecomposer:
    """Recognize comparisons involving catalog companies and one metric."""

    def detect(self, query: str, inventory=()) -> dict:
        question = normalize("NFKC", query).casefold()
        mentions = _company_mentions(question, inventory) if _COMPARISON.search(question) else []
        companies = [company for _, _, company in mentions]
        report_year, metric_question = split_report_year(question)
        years = set(_YEAR.findall(metric_question))
        metrics = {
            _METRIC_RULES[int(match.lastgroup[1:])][1] for match in _METRIC.finditer(question)
        }
        valid = 2 <= len(companies) <= 4 and len(years) <= 1 and len(metrics) == 1
        year = next(iter(years), report_year) if len(years) <= 1 else ""
        metric = next(iter(metrics)) if len(metrics) == 1 else ""
        if valid and report_year and year != report_year:
            # A year stated between company names may qualify only the first company.
            shared_question = f"{question[:mentions[0][0]]} {question[mentions[-1][1]:]}"
            shared_report, shared_metric = split_report_year(shared_question)
            valid = shared_report == report_year and year in _YEAR.findall(shared_metric)
        per_company = [
            f"{company} {year} {metric}" if year else f"{company} {metric}"
            for company in companies
        ] if valid else []
        return {
            "is_comparison": valid, "companies": companies, "metric": metric,
            "year": year, "report_year": report_year if valid else "",
            "per_company_queries": per_company,
        }
