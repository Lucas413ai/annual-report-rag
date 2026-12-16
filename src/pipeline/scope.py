"""Resolve the named report source independently of the requested accounting period."""

from dataclasses import dataclass
import re
from unicodedata import normalize

from src.query_rewriting.comparison_decomposer import _company_mentions
from src.utils.report_metadata import explicit_report_year


@dataclass(frozen=True)
class ReportScope:
    companies: tuple[str, ...] = ()
    report_year: str = ""
    unavailable: bool = False
    # Only set when a year is local to a company, e.g. A 2025年报和 B 2024年报.
    company_years: tuple[tuple[str, str], ...] = ()

    def year_for(self, company: str) -> str:
        return dict(self.company_years).get(company, self.report_year)


_PREFIX = re.compile(r"^(?:(?:请问|请|帮我|查一下|查询|比较|对比|看看|查查|依据|按|根据)\s*)+")
_SUBJECT = re.compile(
    r"(?:^|[，,。:：\s]|收录的|查一下|请问|查询)"
    r"([\u3400-\u9fff]{2,10}?)(?:的)?(?:"
    r"(?:19|20)\d{2}年(?:年度报告|年报|度报告|报|营业收入|营收|净利润|总资产)"
    r"|的(?:营业收入|营收|净利润|总资产|股票代码|董事长))"
)
_GENERIC = re.compile(
    r"年报|报告|公司|企业|行业|全部|所有|各家|哪家|它们|这家|上家|前者|后者|"
    r"数据|指标|财务|统计|披露|分析|查询|比较|依据|请|根据|查看|当前|表中|合计|合并|"
    r"年度|期间|季度|去年|今年|上年|截至|平均|最高|最低|最大|最小|一共|相关|"
    r"现金流|利润|收入|营收|资产|归母|扣非|研发|成本|哪些|如何|为什么|前面|上面|刚才|"
    r"整体|当期|本期|同期|母子|其他|这两|过去|汇总|同行|每年|分别|公告|原文|口径"
)
_PARTNER = re.compile(
    r"^(?:和|与|及|、|跟)\s*([\u3400-\u9fff]{2,8}?)(?:的|在|谁|哪家|(?:19|20)\d{2}年|营收|营业收入|净利润|总资产)"
)


def resolve_scope(query: str, inventory) -> ReportScope:
    """A bare metric year stays searchable in later reports' comparative columns."""
    text = normalize("NFKC", query).casefold().strip()
    entries = _company_mentions(text, inventory)
    companies = tuple(entry[2] for entry in entries)
    year = explicit_report_year(text)
    if not companies:
        # A named but unavailable report must not become a global search. For
        # generic questions with no subject, leave the full inventory accessible.
        subjects = _SUBJECT.findall(_PREFIX.sub("", text))
        unavailable = bool(inventory) and any(not _GENERIC.search(name) for name in subjects)
        return ReportScope(report_year=year, unavailable=unavailable)
    if len(entries) == 1:
        start, end, _ = entries[0]
        other = _PARTNER.match(text[end:].lstrip())
        preceding = re.fullmatch(r"([\u3400-\u9fff]{2,8}?)(?:和|与|及|、|跟)", _PREFIX.sub("", text[:start].strip()))
        for match in (other, preceding):
            if match and not _GENERIC.search(match[1]) and not _company_mentions(match[1], inventory):
                return ReportScope(companies, year, unavailable=True)
    if len(entries) > 1:
        local = []
        for i, (_, end, name) in enumerate(entries):
            stop = entries[i + 1][0] if i + 1 < len(entries) else len(text)
            local_year = explicit_report_year(text[end:stop])
            if local_year:
                local.append((name, local_year))
        if len(local) > 1 or (local and local[0][0] != companies[-1]):
            return ReportScope(companies, company_years=tuple(local))
    return ReportScope(companies, year)
