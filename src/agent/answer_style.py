"""只重排本轮已核验内容，不让模型根据聊天记录重新猜数。"""
from decimal import Decimal, ROUND_HALF_UP
import re

from .financial_answers import compact_money

_EXPLAIN = {
    "营业收入": "这是经营业务取得的收入，扣掉成本、费用和税费后才谈得上赚了多少。",
    "归母净利润": "这里看的是属于母公司股东的那部分利润，和实际收到的现金是两回事。",
    "扣非归母净利润": "这个数字剔除了非经常性损益，方便观察日常经营的盈利情况。",
    "合并净利润": "这里包含少数股东享有的利润，和归母净利润的口径不同。",
    "经营现金流净额": "它看的是经营活动实际收到的钱减去付出去的钱，负数表示净流出。",
    "总资产": "这是期末的资产总额，其中也包括通过负债取得的资产。",
    "归母净资产": "这是期末归属于母公司股东的权益。",
}
_TITLES = {"plain": "换个说法", "short": "只看重点", "method": "核对算法", "detail": "完整回答",
           "verify": "核对年报原文"}


def _headline(result):
    answer = result["answer"].strip()
    lines = answer.splitlines()
    op = result.get("operation")
    evidence = result.get("evidence", [])
    if op == "list" and len(evidence) == 1 and evidence[0].get("amount") is not None:
        fact = evidence[0]
        prefix = lines[0].split("：", 1)[0]
        return f"{prefix}约为 {compact_money(Decimal(fact['amount']))}。"
    if op == "margin":
        return "，".join([lines[0].rstrip("。"), *lines[1:-1:2]]) + "。"
    if op in ("yoy", "yoy_delta"):
        return "".join(lines[:max(1, len(evidence) // 2)])
    if op in ("list", "subtract", "gap") and len(lines) > 1 and "比" not in lines[0]:
        return "\n".join(lines[:3]) + ("\n其余数据可回复“完整回答”查看。" if len(lines) > 3 else "")
    if result.get("route") == "react":
        # 只摘取完整原句，保留与结论相邻的限定，避免断章取义。
        return lines[0] if len(lines) > 1 else answer
    return lines[0]


def _plain(result):
    lead = _headline(result)
    op = result.get("operation")
    evidence = result.get("evidence", [])
    if op == "margin" and len(evidence) == 2:
        rate = re.search(r"([+-]?\d+(?:\.\d+)?)%", result["answer"])
        if rate and evidence[0].get("metric"):
            amount = Decimal(rate[1])
            profit = next((e.get("metric") for e in evidence if "净利润" in e.get("metric", "")), "净利润")
            return f"{lead}\n每 100 元营业收入，对应的{profit}约为 {amount} 元。"
    if op in ("yoy", "yoy_delta") and len(evidence) == 2 and all(e.get("amount") for e in evidence):
        now, before = evidence
        return (f"{lead}\n上年是 {compact_money(Decimal(before['amount']))}，"
                f"本年是 {compact_money(Decimal(now['amount']))}。")
    metrics = result.get("requested_metrics") or []
    if len(metrics) == 1 and metrics[0] in _EXPLAIN:
        return lead + "\n" + _EXPLAIN[metrics[0]]
    return lead


def _method(result):
    calculations = result.get("calculations") or []
    op = result.get("operation")
    if not calculations:
        if op == "list" and result.get("evidence"):
            return "这项数据直接取自年报披露行。若显示为亿元，原始金额（元）除以一亿即可。\n" + result["answer"]
        return "上条回答没有单独的计算记录。可以对照下方原文核实。"
    formula = {
        "yoy_delta": "同比差额 = 本期金额 − 上年同期金额。",
        "margin": "净利率 = 对应口径的净利润 ÷ 营业收入 × 100%。",
        "gap": "绝对差额 = 较大值 − 较小值。",
        "subtract": "差额按提问顺序相减。",
    }.get(op, "以下按年报原始金额计算。")
    if op == "yoy":
        formula = "基期为正时，同比增速 =（本期 − 上年同期）÷ 上年同期 × 100%。基期非正时只算差额。"
    lines = [_headline(result), formula]
    for calc in calculations[:4]:
        expr = calc.get("expression", "")
        if not re.fullmatch(r"[-+*/().\d ]{1,180}", expr):
            continue
        rounded = Decimal(calc["result"]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        unit = ""
        if result.get("route") == "finance":
            unit = " 元"
            if expr.endswith("*100"):
                unit = " 个百分点" if expr.count("/") == 2 else "%"
        lines.append(expr.replace("*", " × ").replace("/", " ÷ ") + f" ≈ {rounded:,.2f}{unit}")
    if len(calculations) > 4:
        lines.append("这里只列出前四项，想核对某一项可以直接问指标名。")
    return "\n".join(lines)


def restyle(result, style):
    if not style or not result or result.get("status") != "answered" or not result.get("references"):
        return None
    render = {"short": _headline, "plain": _plain, "method": _method, "detail": lambda r: r["answer"],
              "verify": lambda r: _headline(r) + "\n可以按下方文件名和 PDF 页码核对上条回答的依据。"}
    return dict(result, answer=render[style](result), preserve_context=True, menu_title=_TITLES[style],
                presentation=None, expand_sources=(style == "verify"))
