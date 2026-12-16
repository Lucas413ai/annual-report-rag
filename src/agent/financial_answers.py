"""Execute checked financial plans. Cache individual public facts, never user turns."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from src.finance.consolidated import consolidated_profit
from src.finance.tickers import read_ticker

from .agent import ReActAgent
from .tools import EvidenceLedger, _file_sha1
from .finance_intent import Intent, MARGIN_PROFITS
from .financial_analysis import company_comparison, margins, trends

SCALE = {"元": Decimal(1), "万元": Decimal(10_000), "亿元": Decimal(100_000_000)}


def money(value, unit):
    amount = (value / SCALE[unit]).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return f"{amount:,.2f} {unit}"


def describe(fact):
    label = "营业总收入" if fact.label == "营业总收入" else fact.metric
    edition = f"{fact.report_year} 年报" + ("摘要" if fact.is_summary else "")
    if fact.adjusted:
        edition += "，调整后"
    return f"{fact.company} {fact.year} 年{label}（{edition}）"


def compact_money(value):
    """Keep exact yuan in the source row while making large figures easy to read."""
    unit = "亿元" if abs(value) >= SCALE["亿元"] else ("万元" if abs(value) >= 10000 else "元")
    return money(value, unit)


def performance_summary(rows, markers, compute):
    """Summarize verified adjacent columns. Never infer business causes from a delta."""
    current, previous = {}, {}
    lines = []
    for index in range(0, len(rows), 2):
        pair = rows[index:index + 2]
        cur, prev = (row[0] for row in pair)
        current[cur.metric], previous[cur.metric] = cur.value, prev.value
        delta = f"({cur.value:f})-({prev.value:f})"
        if prev.value > 0:
            rate = compute(f"({delta})/{prev.value:f}*100", pair).quantize(
                Decimal(".01"), rounding=ROUND_HALF_UP)
            note = f"同比{rate:+.2f}%"
        else:
            change = compute(delta, pair)
            note = f"较上年{'增加' if change >= 0 else '减少'} {compact_money(abs(change))}"
        label = "营业总收入" if cur.label == "营业总收入" else cur.metric
        lines.append(f"{label} {compact_money(cur.value)}，{note} [{markers[cur.pdf_sha1, cur.page_index]}]")

    profit, last_profit = current["归母净利润"], previous["归母净利润"]
    if profit > 0 > last_profit:
        trend = "归母净利润由亏转盈"
    elif profit < 0 < last_profit:
        trend = "归母净利润由盈转亏"
    elif profit < 0 and last_profit < 0:
        trend = "归母净亏损" + ("收窄" if profit > last_profit else "扩大" if profit < last_profit else "持平")
    else:
        trend = "归母净利润" + ("增加" if profit > last_profit else "减少" if profit < last_profit else "持平")
    revenue = current["营业收入"] - previous["营业收入"]
    cash = current["经营现金流净额"]
    flow = "净流入" if cash > 0 else "净流出" if cash < 0 else "收支平衡"
    first = rows[0][0]
    intro = (f"{first.company} {first.year} 年营收{'增长' if revenue > 0 else '下降' if revenue < 0 else '持平'}，"
             f"{trend}，经营活动现金{flow}。")
    if profit > 0 and cash < 0:
        lines.append("公司当年盈利，但经营现金净流出。可进一步核对存货、应收款和采购付款的变化。")
    return [intro, *lines]


class FinancialAnswers:
    def __init__(self, store, pdf_dir, *, cache_size=512):
        self.store = store
        self.pdf_dir = Path(pdf_dir).resolve()
        self._lookup = lru_cache(maxsize=cache_size)(self._fetch)
        self._companies = lru_cache(maxsize=2 if cache_size else 0)(
            lambda revision: tuple(self.store.companies()))
        self._years = lru_cache(maxsize=64 if cache_size else 0)(
            lambda revision, company, edition: tuple(self.store.years(company, edition)))

    def revision(self):
        try:
            stat = self.store.path.stat()
            return stat.st_mtime_ns, stat.st_size, stat.st_ino
        except FileNotFoundError:
            return None

    def companies(self):
        return list(self._companies(self.revision()))

    def available_years(self, company, edition=None):
        return self._years(self.revision(), company, edition)

    def _fetch(self, revision, company, year, metric, edition):
        return self.store.lookup(company, year, metric, edition)

    def _fact(self, revision, company, year, metric, edition):
        if metric == "合并净利润":
            parent = self._fact(revision, company, year, "归母净利润", edition)
            return consolidated_profit(self.pdf_dir / parent.file_name, parent) if parent else None
        fact = self._lookup(revision, company, year, metric, edition)
        if fact is None or fact.year != year or fact.metric != metric:
            return None
        if edition is not None and fact.report_year != edition:
            return None
        # An operator may replace/delete a PDF before refreshing SQLite.
        path = (self.pdf_dir / fact.file_name).resolve()
        if path.parent != self.pdf_dir or not path.is_file():
            return None
        stat = path.stat()
        if _file_sha1(path, stat.st_size, stat.st_mtime_ns) != fact.pdf_sha1:
            return None
        return fact

    def can_verify_consolidated(self, company, year):
        return self._fact(self.revision(), company, year, "合并净利润", None) is not None

    def has_full_report(self, company, year):
        fact = self._fact(self.revision(), company, year, "营业收入", year)
        return bool(fact and not fact.is_summary)

    def ticker(self, company):
        years = self.available_years(company)
        if not years:
            return None
        fact = self._fact(self.revision(), company, years[0], "营业收入", years[0])
        if fact:
            return read_ticker(self.pdf_dir / fact.file_name, fact.pdf_sha1, company, fact.report_year)
        return None

    def briefing_headline(self, company, year, analysis):
        """Require the stated fiscal edition and a checkable source for every headline number."""
        source = self._fact(self.revision(), company, year, "营业收入", year)
        refs = analysis.get("references", ())
        if (not source or not refs or any(r.get("company") != company or r.get("pdf_sha1") != source.pdf_sha1
                                         for r in refs)):
            return None
        pages = {r.get("page_index"): r["cited_index"] for r in refs}
        primary = []
        markers = []
        for field, label in (("营业收入", "营收"), ("归母净利润", "归母净利润"), ("经营现金流净额", "经营现金流")):
            fact = self._fact(self.revision(), company, year, field, year)
            if not fact or fact.pdf_sha1 != source.pdf_sha1 or fact.page_index not in pages:
                continue
            primary.append(f"{label} {compact_money(fact.value)}")
            markers.append(pages[fact.page_index])
        if not primary:
            return None
        return "，".join(primary) + "。" + "".join(f"[{i}]" for i in dict.fromkeys(markers))

    @staticmethod
    def _register(ledger, fact):
        return ledger.register(
            "financial", fact.pdf_sha1, fact.company, [fact.page_index],
            f"{describe(fact)}：{fact.value:f} 元。\n原文行：{fact.evidence}",
            file_name=fact.file_name, report_year=fact.report_year,
            original_row=fact.evidence, metric=fact.metric, year=fact.year,
            amount=format(fact.value, "f"), is_summary=fact.is_summary,
        )

    def lookup(self, ledger, company, year, metric, report_year=None):
        fact = self._fact(self.revision(), company, year, metric, report_year)
        return self._register(ledger, fact) if fact else None

    def run(self, plan: Intent):
        revision = self.revision()
        periods = plan.years
        if not periods:
            available = [self._years(revision, c, plan.report_year) for c in plan.companies]
            if not all(available):
                if plan.report_year:
                    missing = "、".join(c for c, years in zip(plan.companies, available) if not years)
                    return {"status": "insufficient_evidence", "reason": "unavailable_period",
                            "answer": f"未收录{missing} {plan.report_year} 年报。若只需该年度数据，可尝试查询其他年报列出的往年数据。"}
                return None
            latest = {max(years) for years in available}
            if not plan.report_year and len(latest) > 1:
                common = sorted(set.intersection(*map(set, available)), reverse=True)
                prior = 2 if plan.op == "trend" else int(plan.op.startswith("yoy") or plan.op == "overview")
                common = [y for y in common if all(y-i in common for i in range(1, prior + 1))]
                years = "、".join(map(str, common))
                return {"status": "clarification", "reason": "different_editions", "common_years": common,
                        "answer": "几家公司的最新年报年份不同。" + (
                            f"共同可查的年份有 {years}，想比较哪一年？" if common else "没有满足本次查询的共同期间。")}
            periods = (plan.report_year or latest.pop(),)
        if plan.relative:
            periods = (periods[0] - plan.relative,)
        if plan.op.startswith("yoy") or plan.op == "overview":
            periods = (periods[0], periods[0] - 1)
        elif plan.op == "trend":
            periods = (periods[0], periods[0] - 1, periods[0] - 2)

        fields = plan.metrics
        if plan.op == "margin":
            fields = (MARGIN_PROFITS[plan.metrics[0]], "营业收入")

        ledger = EvidenceLedger()
        rows, trace = [], []
        for company in plan.companies:
            fixed_edition = plan.report_year
            for metric in fields:
                edition = fixed_edition
                for year in periods:
                    started = perf_counter()
                    fact = self._fact(revision, company, year, metric, edition)
                    if fact is None:
                        available = self._years(revision, company, None)
                        if available and (year not in available or (plan.report_year and
                                not self._years(revision, company, plan.report_year))):
                            label = (f"未收录{company} {plan.report_year} 年报。" if plan.report_year and
                                     not self._years(revision, company, plan.report_year)
                                     else f"财务表中没有{company} {year} 年的{metric}。")
                            periods_label = "、".join(map(str, available))
                            return {"status": "insufficient_evidence", "reason": "unavailable_period",
                                    "answer": label + f"当前年报表格覆盖 {periods_label} 年，往年列值与当年年报需区分。"}
                        if metric == "合并净利润" and len(plan.metrics) == 1 and len(plan.companies) == 1:
                            parent = self._fact(revision, company, year, "归母净利润", edition)
                            if parent and parent.is_summary:
                                return {"status": "insufficient_evidence", "reason": "summary_only",
                                        "answer": f"{company}这份{parent.report_year}年报是摘要，缺少可核验的合并利润表。"
                                                  f"可以查{year}年的归母净利润或扣非归母净利润。"}
                        if plan.op in ("margin", "trend", "compare"):
                            return {"status": "insufficient_evidence", "reason": "incomplete_series",
                                    "answer": f"缺少同一份报告中可核对的{company} {year} 年{metric}，"
                                              "这次无法完整计算。可以先查单年指标。"}
                        return None
                    if plan.op in ("margin", "compare", "overview"):
                        fixed_edition = fact.report_year
                    if len(periods) > 1:
                        edition = fact.report_year
                    record = self._register(ledger, fact)
                    if not record:
                        return None
                    rows.append((fact, record["id"]))
                    trace.append({"tool": "lookup_financials", "round": 1, "status": "ok",
                                  "arguments": {"company": company, "year": year, "metric": metric},
                                  "evidence_ids": [record["id"]],
                                  "elapsed_seconds": round(perf_counter() - started, 6)})
        if self.revision() != revision:
            return None
        evidence = list(ledger.evidence.values())
        refs = ReActAgent._references(evidence)
        markers = {(r["pdf_sha1"], r["page_index"]): r["cited_index"] for r in refs}
        lines = []
        values = []
        for fact, _ in rows:
            cite = markers[fact.pdf_sha1, fact.page_index]
            lines.append(f"{describe(fact)}：{money(fact.value, plan.unit)} [{cite}]")
            values.append(format(fact.value, "f"))

        def compute(formula, operands):
            start = perf_counter()
            result = ledger.add_calculation(formula, [row[1] for row in operands])
            trace.append({"tool": "calculate", "round": 1, "status": "ok", "arguments": {},
                          "evidence_ids": result["evidence_ids"], "calculation": result,
                          "elapsed_seconds": round(perf_counter() - start, 6)})
            return Decimal(result["result"])

        presentation = {}
        if plan.op == "compare":
            comparison = company_comparison(rows, markers, compute, compact_money)
            if comparison is None:
                return {"status": "insufficient_evidence", "reason": "incompatible_facts",
                        "answer": "两家公司的报告版本或年份未能核齐，请指定同一年份再比较。"}
            lines, presentation = comparison
        elif plan.op in ("margin", "trend"):
            def display(amount):
                if plan.unit != "元":
                    return money(amount, plan.unit)
                if plan.op == "trend":
                    amounts = [abs(f.value) for f, _ in rows if f.value]
                    smallest = min(amounts, default=0)
                    unit = "亿元" if smallest >= 1_000_000 else "万元" if smallest >= 10000 else "元"
                    if not amount or abs(amount) >= SCALE[unit] / 100:
                        return money(amount, unit)
                return compact_money(amount)

            derived = (margins(rows, markers, compute, plan.metrics[0], display) if plan.op == "margin"
                       else trends(rows, markers, compute, display))
            if derived is None:
                return {"status": "insufficient_evidence", "reason": "incompatible_facts",
                        "answer": "无法确认数据可比或计算基数为正，暂不计算。可以先核对年报原表。"}
            lines, values = derived
        elif plan.op == "overview":
            lines = performance_summary(rows, markers, compute)
            values = values[::2]
        elif plan.op.startswith("yoy"):
            values = []
            conclusions = []
            for i in range(0, len(rows), 2):
                pair = rows[i:i + 2]
                cur, prev = (row[0] for row in pair)
                diff = f"({cur.value:f})-({prev.value:f})"
                prefix = f"{cur.company} {cur.year} 年{cur.metric}"
                if plan.op == "yoy_delta":
                    change = compute(diff, pair)
                    conclusions.append(f"{prefix}同比差额为 {money(change, plan.unit)}（本期减上期）。")
                    values.append(f"{change:.2f}")
                elif prev.value <= 0:
                    change = compute(diff, pair)
                    trend = "增加" if change >= 0 else "减少"
                    if cur.metric == "经营现金流净额" and cur.value < 0 and prev.value < 0:
                        trend = "净流出收窄" if change > 0 else "净流出扩大"
                        prefix = f"{cur.company} {cur.year} 年经营现金"
                    elif "净利润" in cur.metric and cur.value > 0 > prev.value:
                        trend = "由亏转盈，较上年增加"
                    elif "净利润" in cur.metric and cur.value < 0 and prev.value < 0:
                        trend = "亏损收窄" if change > 0 else "亏损扩大"
                    detail = f"{trend} {compact_money(abs(change))}" if change else "与上年持平"
                    conclusions.append(f"{prefix}{detail}。上年基数非正，不计算常规同比增速。")
                    values.append(f"差额 {change:f} 元")
                else:
                    rate = compute(f"({diff})/{prev.value:f}*100", pair).quantize(
                        Decimal(".01"), rounding=ROUND_HALF_UP)
                    direction = "增长" if rate > 0 else "下降" if rate < 0 else "变动"
                    conclusions.append(f"{prefix}同比{direction} {abs(rate):.2f}%。")
                    values.append(str(rate))
            lines = conclusions + lines
        elif plan.op in {"gap", "subtract"}:
            a, b = (row[0].value for row in rows)
            if plan.op == "gap" and a < b:
                a, b = b, a
            diff = compute(f"({a:f})-({b:f})", rows)
            lines.insert(0, ("绝对差额" if plan.op == "gap" else "相减结果") + f"为 {money(diff, plan.unit)}。")
            values = [f"{diff:.2f}"]
        elif plan.op in {"max", "min"}:
            best = (max if plan.op == "max" else min)(row[0].value for row in rows)
            values = [f.company for f, _ in rows if f.value == best]
            suffix = "最高" if plan.op == "max" else "最低"
            lines.insert(0, "、".join(values) + ("并列" if len(values) > 1 else "") + suffix + "。")
        elif len(plan.companies) == 2 and len(plan.metrics) == 1 and len(rows) == 2:
            a, b = sorted((f for f, _ in rows), key=lambda f: f.value, reverse=True)
            diff = compute(f"({a.value:f})-({b.value:f})", rows)
            lines.insert(0, f"{a.year} 年，{a.company}的{a.metric}比{b.company}高 {compact_money(diff)}。"
                         if diff else f"两家公司 {a.year} 年的{a.metric}相同。")
        elif len(rows) == 1 and plan.unit == "元" and abs(rows[0][0].value) >= 10000:
            fact = rows[0][0]
            lines[0] = lines[0].replace(" 元 [", f" 元（约 {compact_money(fact.value)}） [")
        if plan.op != "compare" and len({f.label for f, _ in rows if f.metric == "营业收入"}) > 1:
            lines.append("各公司收入行名称有差异，比较按各自披露口径列示。")
        return dict(status="answered", answer="\n".join(lines), value=values[0] if len(values) == 1 else values,
                    operation=plan.op, requested_metrics=list(plan.metrics), presentation=presentation,
                    references=refs, cited_indices=[r["cited_index"] for r in refs],
                    trace=trace, evidence=evidence, calculations=list(ledger.calculations.values()),
                    tool_calls=len(trace), rounds=1)
