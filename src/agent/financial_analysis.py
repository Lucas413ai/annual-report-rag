"""Derived financial answers. Every calculation uses the question's own evidence ledger."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP


def _percent(value):
    return value.quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


def _refs(facts, markers):
    numbers = dict.fromkeys(markers[f.pdf_sha1, f.page_index] for f in facts)
    return "".join(f"[{i}]" for i in numbers)


def company_comparison(rows, markers, compute, display):
    """Compare two complete triples. Do not infer an overall winner across industries."""
    if len(rows) != 6:
        return None
    sides = (rows[:3], rows[3:])
    firms, rates = [], []
    for side in sides:
        sales, profit, cash = (r[0] for r in side)
        if len({(r[0].pdf_sha1, r[0].year, r[0].company) for r in side}) != 1:
            return None
        rates.append(compute(f"({profit.value:f})/{sales.value:f}*100", [side[1], side[0]]) if sales.value > 0 else None)
        firms.append((sales, profit, cash))
    a, b = firms
    names = [a[0].company, b[0].company]
    if names[0] == names[1] or a[0].year != b[0].year:
        return None
    same_income = a[0].label == b[0].label
    parts = []
    if same_income and a[0].value != b[0].value:
        parts.append(names[int(a[0].value < b[0].value)] + "营收更高")
    if a[1].value != b[1].value:
        better = int(a[1].value < b[1].value)
        parts.append(names[better] + ("归母净亏损更小" if max(a[1].value, b[1].value) < 0 else "归母净利润更高"))
    if not parts:
        parts.append("两家归母净利润相同")
    conclusion = f"{a[0].year} 年，" + "，".join(parts) + "。"
    labels = [f"{name} {_refs(facts, markers)}" for name, facts in zip(names, firms)]
    cells = []
    for idx, label in enumerate(("营业收入", "归母净利润", "经营现金流")):
        if idx == 0:
            label = a[0].label if same_income else "披露收入"
        cells.append([label, *(display(side[idx].value) for side in firms)])
    cells.insert(2, ["归母净利率", *(f"{_percent(r):.2f}%" if r is not None else "不适用" for r in rates)])
    if not same_income:
        note = f"{names[0]}用{a[0].label}，{names[1]}用{b[0].label}，口径不同，收入及利润率不作排名。"
    elif None in rates:
        note = "收入非正的公司不计算归母净利率。"
    else:
        note = f"归母净利率按归母净利润 ÷ {a[0].label}计算。"
    cash_flags = [x[0].company for x in firms if x[1].value > 0 and x[2].value < 0]
    if cash_flags:
        note += "、".join(cash_flags) + "归母盈利，但经营现金净流出。"
    matrix = [["指标", *labels], *cells]
    lines = [conclusion, *("  |  ".join(row) for row in matrix), note]
    return lines, {"headline": conclusion, "rows": matrix, "note": note}


def margins(rows, markers, compute, name, display):
    """The income and profit of each firm must belong to the same report and period."""
    details, rates, labels = [], [], []
    for offset in range(0, len(rows), 2):
        pair = rows[offset:offset + 2]
        profit, income = (r[0] for r in pair)
        if (profit.pdf_sha1 != income.pdf_sha1 or profit.year != income.year
                or profit.company != income.company or income.value <= 0):
            return None
        rate = compute(f"({profit.value:f})/{income.value:f}*100", pair)
        rates.append(rate)
        labels.append(income.label)
        details.append(f"{profit.company}  {_percent(rate):.2f}% {_refs([profit, income], markers)}\n"
                       f"{profit.metric} {display(profit.value)}，{income.label} {display(income.value)}")
    year = rows[0][0].year
    same_basis = len(set(labels)) == 1
    if not same_basis:
        intro = f"{year} 年各公司披露的收入口径不同，分列{name}，不作排名。"
    elif len(rates) == 2:
        high, low = (0, 1) if rates[0] >= rates[1] else (1, 0)
        a, b = rows[2 * high][0], rows[2 * low][0]
        if rates[high] == rates[low]:
            intro = f"{year} 年两家公司{name}相同。"
        else:
            left, right = rows[2 * high + 1][0], rows[2 * low + 1][0]
            formula = f"(({a.value:f})/{left.value:f}-({b.value:f})/{right.value:f})*100"
            gap = _percent(compute(formula, rows))
            by = f"{gap:.2f} 个百分点" if gap else "不到 0.01 个百分点"
            intro = f"{year} 年，{a.company}的{name}比{b.company}高 {by}。"
    else:
        intro = f"{year} 年{name}"
    formula = f"按{rows[0][0].metric} ÷ {labels[0] if same_basis else '各自披露的收入'} × 100% 计算。"
    if len(rates) == 2 and same_basis and abs(_percent(rates[0]) - _percent(rates[1])) != _percent(abs(rates[0] - rates[1])):
        formula += "差距按未四舍五入的比率计算。"
    if len(rates) > 1:
        formula += "这项比率只比较每元收入对应的利润，不能单独判断整体经营优劣。"
    return [intro, *details, formula], [f"{_percent(r):.2f}" for r in rates]


def trends(rows, markers, compute, display):
    """A descending sequence in the ledger becomes three chronological observations."""
    lines, values = [], []
    for offset in range(0, len(rows), 3):
        group = rows[offset:offset + 3][::-1]
        first, mid, last = (r[0] for r in group)
        if len({r[0].pdf_sha1 for r in group}) != 1:
            return None
        if first.value < mid.value < last.value:
            movement = "连续两年上升"
        elif first.value > mid.value > last.value:
            movement = "连续两年下降"
        elif mid.value > max(first.value, last.value):
            movement = "先升后降"
        elif mid.value < min(first.value, last.value):
            movement = "先降后升"
        else:
            movement = "总体上升" if last.value > first.value else "总体下降" if last.value < first.value else "持平"
        label = last.label if last.metric == "营业收入" else last.metric
        lines.append(f"{last.company} {first.year}—{last.year} 年{label}{movement}。"
                     f"{_refs([first, mid, last], markers)}")
        for i, (fact, _) in enumerate(group):
            note = ""
            if i:
                prev = group[i-1][0]
                delta = f"({fact.value:f})-({prev.value:f})"
                pair = group[i-1:i+1]
                if prev.value > 0:
                    rate = _percent(compute(f"({delta})/{prev.value:f}*100", pair))
                    note = f"同比 {rate:+.2f}%" if rate else "同比约 0.00%"
                else:
                    diff = compute(delta, pair)
                    if prev.value < 0 < fact.value and "净利润" in fact.metric:
                        note = "扭亏为盈，"
                    note += (f"较上年{'增加' if diff > 0 else '减少'} {display(abs(diff))}" if diff else "与上年持平")
            lines.append(f"{fact.year} 年  {display(fact.value)}" + (f"  {note}" if note else ""))
            values.append(format(fact.value, "f"))
    return lines, values
