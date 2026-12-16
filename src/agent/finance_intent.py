"""Conservative Chinese financial intents. Unsupported clauses stay with ReAct."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
import re
from unicodedata import normalize


MARGIN_PROFITS = {"归母净利率": "归母净利润", "扣非净利率": "扣非归母净利润", "合并净利率": "合并净利润"}
ALIASES = {
    "归母净利率": ("归母净利润率", "归母口径净利率", "盈利能力"),
    "扣非净利率": ("扣非净利润率", "扣非归母净利率"),
    "合并净利率": ("合并净利润率", "合并口径净利率"),
    "营业收入": ("营收", "营业总收入", "营业(总)收入", "营业额"),
    "合并净利润": ("合并口径净利润", "合并口径的净利润", "合并报表净利润", "合并利润表净利润",
                "合并利润表中的净利润", "合并利润表列示的净利润", "合并利润表的净利润"),
    "归母净利润": ("归母利润", "归属于上市公司股东的净利润", "归属于母公司股东的净利润",
                "归属于母公司所有者的净利润", "归属于上市公司股东净利润"),
    "扣非归母净利润": ("扣非净利润", "扣非后归母净利润", "扣非后净利润", "扣非归母",
                  "归属于上市公司股东的扣除非经常性损益的净利润"),
    "经营现金流净额": ("经营活动产生的现金流量净额", "经营性现金流净额", "经营活动现金流量净额",
                 "经营活动现金流净额", "经营现金流量净额", "经营净现金流", "经营现金流", "经营性现金流"),
    "总资产": ("资产总额", "资产合计"),
    "归母净资产": ("归属于上市公司股东的净资产", "归属于母公司所有者权益合计", "归母权益"),
}
_INDEX = {alias: name for name, forms in ALIASES.items() for alias in (name, *forms)}
_METRIC = re.compile("|".join(map(re.escape, sorted(_INDEX, key=len, reverse=True))))
_REPORT = re.compile(r"((?:19|20)\d{2})年(?:的)?(?:年度报告|度报告|年?报告(?!期)|年?报(?!告|表))")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?:年度?|年底)?(?!\d)")
_FOLLOW = re.compile(r"上年|上一年|前一年|去年|同比|增速|增长率|那|同一|刚才|这家|该公司|它|这两|呢|还有|再查|换成|再看|改成|改为|换算")
_TREND = re.compile(r"(?:最近|近|过去|连续|这)(?:三|3)年(?:的)?|(?:三|3)年(?=趋势|走势|变化)")
_RANGE = re.compile(r"(?<!\d)((?:19|20)\d{2})年?(?:至|到|[-—–~])((?:19|20)\d{2})年?(?!\d)")
# A recognised column name inside a longer clause is not sufficient. Unconsumed
# text may specify a segment, quarter, condition, second entity or another task.
_FILLER = re.compile(
    r"保留正负号和两位小数|保留两位小数|只给出公司简称|并引用两家报告|绝对差额|"
    r"归属口径|本报告期末|这个报告期末|同一报告期末|报告期末|报告期内|本报告期|报告期|"
    r"年度报告|年报|报告摘要|摘要|本报告|报告|本期|当期|当年|期末|年末|年底|年终|最新|"
    r"同比变化率|同比增长率|同比增幅|同比增速|同比增长|同比下降|同比变化|增长率|增速|增幅|同比|如何|"
    r"上一年|前一年|去年|上年|两年|两家|这两家|两者|该公司|这家公司|这家|公司|刚才那家|刚才|"
    r"多少|几亿|几个亿|百分数|元为单位|单位|回答|数字|查询|告诉我|请问|"
    r"相差多少钱|差多少钱|相差|差多少|差额|减去|减少|增加|增长|变化|对比|比较|分别|哪个|哪家|更高|更低|最高|最低|"
    r"相对|相比|披露|数据|依据|显示|按照|计算|等于|给出|具体|再查|一下|换成|改成|改为|"
    r"换算|万元|亿元|人民币|帮我|麻烦|能否|先看|这轮|只看|看下|看看|有多大|可以|"
    r"[请问按从中为以用元的在有多少是和与及跟到里各再查算看了那呢吗它谁比高低能把将啊呀下也并、,。!?？:；;~]"
)


def clean(text: str) -> str:
    return re.sub(r"\s+", "", normalize("NFKC", text)).casefold()


def unique(items):
    return tuple(dict.fromkeys(items))


@dataclass(frozen=True)
class Intent:
    companies: tuple[str, ...]
    metrics: tuple[str, ...]
    years: tuple[int, ...]
    report_year: int | None
    op: str
    unit: str
    relative: int = 0
    residual: str = ""


def parse(text: str, companies: list[str]) -> Intent:
    text = clean(text)
    text = text.replace("今年", f"{date.today().year}年")
    span = _RANGE.search(text)
    if span and int(span[2]) - int(span[1]) == 2:
        text = text[:span.start()] + span[2] + "年近三年" + text[span.end():]
    if re.fullmatch(r"(?:那|再|看看|看下|看|分析一下)?(?:趋势|走势)呢?[?。]?", text):
        text = "近三年趋势"
    if "去年" in text and not re.search("同比|相比|去年比|比去年", text):
        text = text.replace("去年", f"{date.today().year - 1}年")
    names = {clean(name): name for name in companies}
    pattern = re.compile("|".join(map(re.escape, sorted(names, key=len, reverse=True))) or r"(?!)")
    subjects = unique(names[m.group()] for m in pattern.finditer(text))
    remaining = pattern.sub(" ", text)
    metrics = unique(_INDEX[m.group()] for m in _METRIC.finditer(remaining))
    remaining = _METRIC.sub(" ", remaining)
    reports = unique(int(y) for y in _REPORT.findall(remaining))
    remaining = _REPORT.sub(" ", remaining)
    years = unique(int(y) for y in _YEAR.findall(remaining))
    remaining = _YEAR.sub(" ", remaining)
    op = "list"
    if _TREND.search(remaining):
        remaining = _TREND.sub("", remaining)
        remaining = re.sub(r"变化趋势|趋势|走势|变化情况|表现如何|怎么样|怎样|截至|分析一下|分析|逐年", "", remaining)
        op = "trend"
        if len(years) > 1 or re.search("同比|增速|增长率|排名|最高|最低|更高|更低|相差|差额|减去|复合", text):
            remaining += "多期复合问题"
    elif any(metric in MARGIN_PROFITS for metric in metrics):
        remaining = re.sub(r"更好|更强|较好|怎么样|怎样|表现|孰强孰弱|好一些|强一些|分析一下|分析", "", remaining)
        op = "margin"
        if re.search("同比|增长|增速|下降|变化|减去|相差|差额|百分点|万元|亿元", text):
            remaining += "复合比率问题"
    elif re.search(r"同比|增长率|增速|增幅|比(?:上年|去年)(?:增长|增加|减少)", text):
        op = "yoy"
        if re.search(r"多少(?:万|亿)?元|(?:增长|增加|减少)额|比(?:上年|去年)(?:增长|增加|减少)了?多少(?!%)", text):
            op = "yoy_delta"
    elif "减去" in text:
        op = "subtract"
    elif re.search("差额|相差|差多少", text):
        op = "gap"
    elif re.search("更高|最高|谁高|哪家高", text):
        op = "max"
    elif re.search("更低|最低|谁低|哪家低", text):
        op = "min"
    unit = "亿元" if re.search("亿元|几亿|几个亿", text) else ("万元" if "万元" in text else "元")
    residual = _FILLER.sub("", remaining).replace(" ", "")
    if len(reports) > 1 or len(years) > 2 or len(subjects) > 1 and len(years) > 1:
        residual = "多个期间或不同报告"
    if re.search("同比.*(更高|更低|相差|差额|减去|排名)|(?:更高|更低|相差|排名).*同比", text):
        residual = "复合比较"
    if op == "list" and re.search(r"增长|变化|减少|增加|高|低", remaining):
        residual = "趋势或条件"
    relative = int(not op.startswith("yoy") and bool(re.search("上一年|上年|前一年|去年", text)))
    return Intent(subjects, metrics, years, reports[0] if reports else None, op, unit,
                  relative, residual)


def resolve(text: str, history: list[dict], companies: list[str]) -> Intent | str | None:
    """Return a complete plan, a clarification, or None to defer to the agent."""
    current = parse(text, companies)
    if current.residual:
        if current.residual in ("更赚钱", "赚钱", "赚得更多", "赚得多") and not current.metrics:
            return "你想比较赚了多少钱（归母净利润），还是每元收入对应多少利润（归母净利率）？"
        if current.residual in ("净利率", "净利润率") and not current.metrics:
            return "净利率可以用不同口径计算。你想看归母净利率、扣非净利率，还是合并净利率？"
        if current.residual == "净利润" and not current.metrics:
            return "你想查归母净利润、扣非归母净利润，还是合并利润表中的净利润？"
        return None
    names, metrics, years, report = current.companies, current.metrics, current.years, current.report_year
    prior = []
    last_names = ()
    inherit_company = True
    for entry in reversed(history):
        if entry["role"] != "user":
            continue
        p = parse(entry["content"], companies)
        if p.residual:
            # Do not jump past an unknown company or a change of subject.
            if not p.companies or not re.fullmatch(
                    "净利润|净利率|净利润率|业绩概览|业绩怎么样|经营情况|经营业绩|业绩|主要风险|经营风险", p.residual):
                break
        if inherit_company and p.companies:
            last_names = unique(p.companies + last_names)
            inherit_company = bool(re.match(r"^(?:再|那)?(?:跟|和|与)", clean(entry["content"])))
        if p.companies or p.metrics or p.years or p.report_year or p.relative:
            prior.append(p)
    last = next((p for p in prior if p.companies), None)
    if not names and last:
        if len(last_names) > 1 and re.search("它|该公司|这家|那家", text):
            return "刚才提到了多家公司。你指的是" + "、".join(last_names) + "中的哪一家？"
        names = last_names
    join = bool(re.match(r"^(?:再|那)?(?:跟|和|与)", clean(text)))
    if join and last and current.companies:
        names = unique(last_names + current.companies)
    selecting = bool(prior and prior[0].metrics and not prior[0].companies and names)
    follow = bool(_FOLLOW.search(text) or not current.companies or join or selecting)
    if (prior and prior[0].op.startswith("yoy") and current.op == "list"
            and not metrics and not current.relative and clean(text).startswith(("换成", "改成", "改为"))):
        current = replace(current, op=prior[0].op)
    if not metrics and (follow or years or report or not last):
        metrics = next((p.metrics for p in prior if p.metrics), ())
    offset = current.relative
    if not years and not report and (follow or not last):
        for p in prior:
            offset += p.relative
            if p.years or p.report_year:
                break
        epoch = next((p for p in prior if p.years or p.report_year), None)
        if epoch:
            years = epoch.years[:1]
            if not current.companies or current.companies == epoch.companies:
                report = epoch.report_year
    elif years and not report and not current.companies and last:
        report = last.report_year
    if not names and (metrics or current.op != "list"):
        return "你想查哪家公司？可以直接回复公司简称，也可以加上年份。"
    if not metrics and names:
        return "要看" + "、".join(names) + "的哪项数据？可选营业收入、归母净利润、总资产，或直接问经营风险。"
    if not metrics or not names:
        return None
    if any(metric in MARGIN_PROFITS for metric in metrics):
        if len(metrics) != 1 or len(years) > 1 or current.op not in ("margin", "list"):
            return None
        if len(names) == 1 and re.search("哪家|谁|哪个|最高|最低|更高|更低|更好|更强", text):
            return f"目前只确定了{names[0]}。想把它和哪家公司比较？"
        current = replace(current, op="margin")
    elif (current.op == "list" and prior and prior[0].op == "trend"
          and not current.metrics and follow and not current.relative):
        current = replace(current, op="trend")
    if current.op == "trend" and (len(metrics) != 1 or len(years) > 1 or len(names) > 3):
        return "一次可以看一项指标、最多三家公司的连续三年变化。你想先看哪一项？"
    if current.op == "margin" and len(names) > 3:
        return "一次可以比较最多三家公司的净利率。想先看哪几家？"
    if len(names) * len(metrics) * max(1, len(years)) > 12:
        return "这次涉及的指标较多，先选几家公司或一个指标比较好吗？"
    if current.op in {"gap", "subtract", "max", "min"} and len(metrics) != 1:
        return "请指定用哪个指标比较，例如营业收入。"
    if current.op in {"gap", "subtract"} and len(names) * max(1, len(years)) != 2:
        return "计算差额需要两个对象，请补充两家公司或两个年份。"
    if current.op in {"max", "min"} and len(names) < 2:
        return "需要比较哪几家公司？"
    if current.op.startswith("yoy") and len(years) == 2 and years[0] != years[1] + 1:
        return None
    return Intent(names, metrics, years, report, current.op, current.unit, offset)
