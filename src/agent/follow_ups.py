"""Build explicit follow-up questions from the user's current sources, never from model instructions."""
from __future__ import annotations

import re

from .finance_intent import Intent, MARGIN_PROFITS, clean, parse, resolve, unique
from .dialogue import REPORT_METRICS as OVERVIEW_METRICS


def overview(query, history, companies):
    text = clean(query).strip("。,!?.~")
    scope = parse(text, companies)
    previous = next((parse(m["content"], companies) for m in reversed(history)
                     if m["role"] == "user"), None)
    if len(scope.companies) == 1 and clean(scope.companies[0]) == text:
        if not previous or (not previous.metrics and not previous.years and not previous.report_year):
            return Intent(scope.companies, OVERVIEW_METRICS, (), None, "overview", "元")
    prior_overview = previous and len(previous.companies) == 1 and previous.residual in {
        "业绩概览", "业绩怎么样", "业绩", "经营情况", "经营业绩"}
    if (prior_overview and not scope.metrics and not scope.residual and scope.op == "list"
            and len(scope.years) <= 1 and len(scope.companies) <= 1
            and not re.search("对比|比较|和|跟|与|换成|亿元|万元", text)
            and (scope.relative or scope.years or scope.companies)):
        return Intent(scope.companies or previous.companies, OVERVIEW_METRICS,
                      scope.years or previous.years, scope.report_year, "overview", "元", scope.relative)
    if not re.fullmatch(
        r"(?:请|能不能|能否|麻烦|帮我|给我|简单|全面|快速|看看|看下|分析|介绍|解读|了解|总结|一下|下|的|"
        r"本期|最近一年|最新一年|最新|公司|这家|这家公司|它|财务|业绩|经营|表现|情况|概览|概况|简报|成绩单|年报|摘要|"
        r"怎么样|怎样|如何|好不好|咋样|赚不赚钱|呢|吗|,|\s|(?:19|20)\d\d年?度?)+",
        re.sub("|".join(re.escape(clean(c)) for c in companies) or r"(?!)", " ", text)
    ) or not re.search("分析|业绩|概览|简报|成绩单|经营情况|财务表现|财务情况|表现如何|怎么样|赚不赚钱", text):
        return None
    if len(scope.years) > 1 or scope.metrics or scope.relative:
        return None
    if (not scope.companies and previous and len(previous.companies) == 1
            and (not previous.residual or prior_overview)):
        return Intent(previous.companies, OVERVIEW_METRICS, scope.years or previous.years[:1],
                      scope.report_year, "overview", "元")
    if len(scope.companies) != 1:
        return None
    return Intent(scope.companies, OVERVIEW_METRICS, scope.years, scope.report_year, "overview", "元")


def clarification_scope(query, history, companies, answer):
    """Recover the period for a choice without silently picking an ambiguous company or metric."""
    kind = ""
    if "哪一家" in answer:
        query = re.sub(r"它|该公司|这家|那家", "", query)
    elif "赚了多少钱" in answer:
        query = re.sub(r"更?赚钱|赚得更多|赚得多", "归母净利润", query)
        kind = "profit_or_rate"
    elif "合并利润表" in answer:
        query = query.replace("净利润", "归母净利润")
        kind = "profit"
    elif "净利率" in answer:
        query = re.sub(r"净利(?:润)?率", "归母净利率", query)
        kind = "margin"
    else:
        return {}
    plan = resolve(query, history, companies)
    if isinstance(plan, Intent):
        return {"companies": plan.companies, "year": plan.years[0] - plan.relative if plan.years else plan.report_year,
                "report_year": plan.report_year, "kind": kind, "op": plan.op, "metrics": plan.metrics}
    return {}


def analysis_follow_up(query, history, companies):
    """Bind short analysis questions to the last unambiguous finance turn only."""
    text = clean(query).strip("。!?~")
    risk = re.fullmatch(r"(?:那|再|它|这家公司|还有|有|都|的|哪些|什么|主要|看看|说说|分析一下|经营|业务)*风险(?:呢|有哪些|是什么|吗)?", text)
    why = re.fullmatch(
        r"(?:那|它|这家公司|这|是|到底|主要|具体|请问|能不能|可以|帮我|分析一下|说说|再|的)*"
        r"(?:为什么|为啥|怎么会|原因|变动原因|增长原因|下降原因|什么原因|怎么回事|是什么原因|解释一下原因)"
        r"(?:会|能|了|这样|这么多|这么快|增长|上涨|上升|下降|下滑|亏损|扭亏为盈|由亏转盈|大涨|大跌|呢|的|造成的|是什么)*", text)
    if not (risk or why):
        return None
    last = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    prior = parse(last, companies)
    if not prior.companies or len(prior.years) > 1 or prior.relative:
        return None
    if prior.residual and prior.residual not in ("业绩概览", "业绩怎么样", "经营情况", "经营风险"):
        return None
    if len(prior.companies) != 1:
        return None
    year = next(iter(prior.years), prior.report_year)
    subject = prior.companies[0] + (f"{year}年" if year else "")
    if risk:
        return subject + "披露的主要经营风险有哪些？请分点说明风险和可能影响，并引用年报。"
    metric = "、".join(prior.metrics) or "营业收入和归母净利润"
    if re.search("亏损|扭亏|由亏", text) and not prior.metrics:
        metric = "归母净利润"
    return (f"{subject}{metric}较上年变动的原因是什么？请先核对变动方向，"
            "再引用对应期间管理层的解释。没有明确解释时说明证据不足，不推测原因。")


def suggestions(result, companies, available, can_verify_consolidated):
    """Each action carries a complete question, so an earlier card keeps its own subject."""
    if not companies:
        return []
    query = result.get("resolved_query", result["query"])
    scope = parse(query, companies)
    facts = [row for row in result["evidence"] if row.get("kind") == "financial"]
    names = unique(row["company"] for row in result["references"] if row.get("company") in companies)
    hint = result.get("choice_scope", {})
    names = names or hint.get("companies") or scope.companies
    year = (facts[0].get("year") if facts else None) or hint.get("year") or next(iter(scope.years), scope.report_year)
    metrics = (result.get("requested_metrics") or hint.get("metrics") or
               unique(row["metric"] for row in facts if row.get("metric")) or scope.metrics)
    metric = next(iter(metrics), "营业收入")
    options = []

    def add(label, question):
        if (clean(query).strip("?。") != clean(question).strip("?。")
                and not any(opt["query"] == question for opt in options)):
            options.append({"label": label, "query": question})

    if result["status"] == "clarification" and len(names) < 2:
        candidates = [name for name in companies if name in result["answer"]]
        if len(candidates) > 1:
            names = tuple(candidates)
    if not names:
        if result["route"] != "catalog":
            add("可查哪些公司", "有哪些公司？")
        for name in companies:
            years = available(name)
            if not years:
                continue
            if year and year not in years:
                continue
            selected = year or years[0]
            if metrics and result["status"] == "clarification":
                add(name, f"{name}{selected}年{metric}")
            else:
                add(name + "业绩", f"{name}{selected}年业绩概览")
            if len(options) == 3:
                break
        return options
    name = names[0]
    years = available(name)
    if not years:
        return []
    common = set(years).intersection(*(available(n) for n in names[1:]))
    subject = "和".join(names)
    if result.get("reason") == "different_editions":
        for selected in result.get("common_years", ())[:3]:
            op = hint.get("op")
            question = "近三年" + metric if op == "trend" else metric
            if op == "compare":
                question = "业绩对比"
            if op and op.startswith("yoy"):
                question += "同比" if op == "yoy" else "同比增加多少元"
                if selected - 1 not in common:
                    continue
            add(f"比{selected}年", f"{subject}{selected}年{question}")
        if not options:
            add("可查哪些公司", "有哪些公司？")
        return options
    year = year or years[0]
    prefix = f"{name}{year}年"
    if result.get("operation") == "briefing":
        add("三年趋势", prefix + "近三年营业收入趋势")
        add("经营风险", f"{prefix}年报披露的主要经营风险有哪些？请分点说明影响。")
        add("对比公司", f"与{name}对比选公司")
        return options
    if result.get("operation") == "compare" and len(names) == 2:
        if year - 1 in common:
            add("上年对比", f"{subject}{year-1}年业绩对比")
        add("算利润差", f"{subject}{year}年归母净利润相差多少元")
        add("比净利率", f"{subject}{year}年归母净利率")
        add("比扣非利润", f"{subject}{year}年扣非归母净利润")
        return options[:3]
    if result["status"] == "clarification" and "目前只确定了" in result["answer"]:
        for candidate in companies:
            if candidate != name and year in available(candidate):
                add(candidate, f"{name}和{candidate}{year}年归母净利率")
            if len(options) == 3:
                break
        return options
    if result["status"] == "insufficient_evidence":
        if result.get("reason") == "unavailable_period":
            for selected in sorted(common, reverse=True):
                if metric in ("合并净利润", "合并净利率") and not all(
                        can_verify_consolidated(n, selected) for n in names):
                    continue
                add(f"查{selected}年", f"{subject}{selected}年{metric}")
                if len(options) == 3:
                    break
            if not options:
                add("可查哪些公司", "有哪些公司？")
            return options
        if year not in years:
            add(f"查{years[0]}年", f"{name}{years[0]}年业绩概览")
            add("可查哪些公司", "有哪些公司？")
            return options
        if "归母净利润" not in metrics:
            add("归母净利润", prefix + "归母净利润")
        if "合并净利润" in metrics:
            add("扣非净利润", prefix + "扣非归母净利润")
        if year - 1 in years:
            add("业绩概览", prefix + "业绩概览")
        add("可查哪些公司", "有哪些公司？")
        return options[:3]
    edition = f"{hint['report_year']}年报中" if hint.get("report_year") else ""
    if result["status"] == "clarification" and hint.get("kind") == "profit_or_rate":
        add("比归母利润", f"{subject}{edition}{year}年归母净利润")
        add("比净利率", f"{subject}{edition}{year}年归母净利率")
        return options
    if result["status"] == "clarification" and hint.get("kind") == "margin":
        for field in MARGIN_PROFITS:
            if field != "合并净利率" or all(can_verify_consolidated(n, year) for n in names):
                add(field, f"{subject}{edition}{year}年{field}")
        return options
    if result["status"] == "clarification" and hint.get("kind") == "profit":
        op = hint.get("op")
        suffix = {"yoy": "同比", "yoy_delta": "同比增加多少元", "gap": "相差多少元",
                  "max": "哪家最高", "min": "哪家最低"}.get(op, "")
        base = f"{subject}{edition}{year}年" + ("近三年" if op == "trend" else "")
        add("归母净利润", base + "归母净利润" + suffix)
        add("扣非净利润", base + "扣非归母净利润" + suffix)
        if op != "trend" and all(can_verify_consolidated(n, year) for n in names):
            if not op.startswith("yoy") or all(can_verify_consolidated(n, year-1) for n in names):
                add("合并净利润", base + "合并净利润" + suffix)
        return options
    if result.get("operation") == "margin":
        if year - 1 in common and (metric != "合并净利率" or all(can_verify_consolidated(n, year-1) for n in names)):
            add("看上年", f"{subject}{year-1}年{metric}")
        for field in ("归母净利率", "扣非净利率"):
            if field != metric:
                add(field, f"{subject}{year}年{field}")
        add("看营收", f"{subject}{year}年营业收入")
        return options[:3]
    if len(names) >= 2:
        if result["status"] == "clarification" and "哪一家" in result["answer"]:
            for candidate in names[:3]:
                add(candidate, f"{candidate}{year}年{metric}")
        else:
            prefix = "和".join(names) + f"{year}年"
            if len(names) == 2 and not re.search("差额|相差|差多少", query):
                add("算差额", prefix + metric + "相差多少元")
            add("比净利率", prefix + "归母净利率")
            for label, field in (("比营收", "营业收入"), ("比归母利润", "归母净利润"), ("比现金流", "经营现金流净额")):
                if field not in metrics:
                    add(label, prefix + field)
        return options[:3]
    if (metrics and year - 1 in years and len(facts) < 2 and not scope.op.startswith("yoy")
            and (metric != "合并净利润" or can_verify_consolidated(name, year - 1))):
        add("看同比", prefix + metric + "同比")
    if (len(metrics) == 1 and year-1 in years and year-2 in years and metric != "合并净利润"
            and result.get("operation") != "trend" and result.get("route") == "finance"):
        add("三年趋势", prefix + "近三年" + metric + "趋势")
    if len(metrics) == 1 and metric == "营业收入" and year == years[0] and result.get("operation") in ("trend", "yoy"):
        if not any(row.get("is_summary") for row in facts):
            add("查变动原因", prefix + "年报如何解释营业收入变化？请引用管理层披露。")
    if len(facts) >= 2 or not metrics:
        if len(metrics) < 3 and "业绩概览" not in query and year - 1 in years:
            add("业绩概览", prefix + "业绩概览")
    if "归母净利润" not in metrics:
        add("归母净利润", prefix + "归母净利润")
    full_report = year == years[0] and not any(f.get("is_summary") for f in facts)
    if result.get("operation") == "overview" and full_report:
        add("深度解读", f"{prefix}深度解读")
    if full_report and "风险" not in query:
        add("经营风险", f"{prefix}年报披露的主要经营风险有哪些？请解释影响。")
    if result.get("operation") == "overview" and len(companies) > 1:
        add("对比公司", f"与{name}对比选公司")
    if "经营现金流净额" not in metrics:
        add("经营现金流", prefix + "经营现金流净额")
    if "营业收入" not in metrics:
        add("看营收", prefix + "营业收入")
    if full_report and "原因" not in query and "如何解释" not in query:
        add("营收变化原因", f"{prefix}年报如何解释营业收入变化？请引用管理层披露。")
    if len(metrics) >= 3:
        add("扣非净利润", prefix + "扣非归母净利润")
        add("总资产", prefix + "总资产")
        if year - 2 in years:
            add("上年业绩", f"{name}{year - 1}年业绩概览")
    return options[:3]
