"""Guided entry points and conservative references to recently discussed companies."""
from __future__ import annotations

import re
from .finance_intent import Intent, clean, parse
from .persona import NAME

REPORT_METRICS = ("营业收入", "归母净利润", "经营现金流净额")
HOME = (("看公司业绩", "有哪些公司"), ("对比两家", "公司对比"),
        ("深度解读", "选择公司做解读"), ("读经营风险", "选择公司看风险"))
_PAGE_SIZE = 9
_PAIR = re.compile(r"^(?:刚才的?|上面(?:的)?|那|这)?(?:两家(?:公司|企业)?|两个公司|两者|二者)")
_ONE = re.compile(r"^(?:那|刚才的?)?(前者|后者|第一家|第二家)(?:公司)?")
_CODE = re.compile(r"(?:(?<![\d.])(?:股票代码|证券代码|代码)\s*[:：]?\s*|^|(?<=[跟和与、比查问看]))"
                   r"([0-9]{6})(?![\d.,%]|(?:[万亿]?元|股(?!票)))")
_COMPARISON = re.compile(r"(?:对比|比较|横向比较|比一比|比一下|比比|比呢|相比)")
_MENU = re.compile(
    r"菜单|主菜单|返回(?:主菜单|首页)|开始(?:使用)?|怎么提问|使用指南|你?有啥功能|功能菜单|/start|/menu|帮助|/help|"
    r"(?:现在)?(?:这个机器人|这个助手|你)?(?:都|能|可以|会|能帮我|是|有)*(?:干嘛|做啥|干啥|做什么|什么|哪些功能|什么功能|怎么用)(?:呢|的|呀)?"
)
_SELECTION = re.compile(r"(有哪些公司|公司对比|选择公司看风险|选择公司做解读|选择公司看趋势|与(.+?)对比选公司)(?:第([1-9]\d{0,3})页)?")


def home(count):
    return dict(status="chat", route="greeting", menu_title=f"{NAME} · 年报研究助手", menu_prompt="你想先看什么？",
                answer=f"你好，我是{NAME}。我能陪你读 {count} 家公司的中文年报，查数字，也能帮你找原文。\n"
                       "试着问“晶方科技2025年营收”，接着问“同比呢”或“怎么算的”。",
                preserve_context=True,
                menu_options=[{"label": title, "query": query} for title, query in HOME])


def ticker_query(query, companies, finance):
    """Resolve codes only in company positions, never amounts or unrelated six-digit strings."""
    text = clean(query).strip("。!?~")
    if not re.search(r"\d{6}|代码", text):
        return query, None
    text = re.sub(r"(?<!\d)(\d{6})(?=20\d{2}年)", r"\1 ", text)
    identifiers = _CODE.findall(text)
    lookup = None
    if identifiers:
        found = {}
        for company in companies:
            ticker = finance.ticker(company)
            if ticker and ticker.code in identifiers:
                found.setdefault(ticker.code, []).append(ticker)
        if any(len(found.get(code, ())) != 1 for code in identifiers):
            return query, dict(status="insufficient_evidence", reason="unverified_ticker",
                               answer="当前年报库没有唯一匹配的股票代码。请检查六位代码或改用公司简称。",
                               menu_options=[{"label": "查看公司", "query": "有哪些公司"}])
        if len(identifiers) == 1 and re.fullmatch(
                r"(?:(?:股票|证券)?代码:?)?\d{6}(?:是哪家(?:公司)?|是哪个公司|是什么公司|对应哪家公司)", text):
            lookup = found[identifiers[0]][0]
        text = _CODE.sub(lambda m: found[m[1]][0].company, text)
        query = text
    names = parse(text, companies).companies
    if len(names) == 1:
        suffix = text.replace(clean(names[0]), "")
        if re.fullmatch(r"(?:请问|查一下|查)?的?(?:股票|证券|公司)?代码(?:是多少|是什么|多少|呢)?", suffix):
            lookup = finance.ticker(names[0])
    if not lookup:
        return query, None
    base = dict(company=lookup.company, kind="identifier", file_name=lookup.filename, pdf_sha1=lookup.digest)
    ref = dict(base, cited_index=1, page_index=lookup.page)
    record = dict(base, id="E1", text=lookup.row, original_row=lookup.row, page_indexes=[lookup.page])
    return query, dict(status="answered", answer=f"{lookup.company}的股票代码是 {lookup.code}。[1]",
                       value=lookup.code, references=[ref], evidence=[record], cited_indices=[1],
                       history_question=lookup.company, operation="ticker")


def navigation(text, companies, finance, catalog=False):
    if _MENU.fullmatch(text):
        return home(len(companies))
    if catalog or text in ("查看支持的公司", "查公司", "选择公司", "选公司", "查年报", "看公司业绩", "换家公司",
                            "你支持哪几家", "有哪几家", "你都有哪些年报", "有什么公司", "有哪些报告可以看"):
        text = "有哪些公司"
    if text in ("读经营风险", "查经营风险", "选择公司查风险"):
        text = "选择公司看风险"
    if text in ("对比两家", "企业对比", "对比公司", "比较两家公司", "对比两家公司", "公司比较"):
        text = "公司对比"
    match = _SELECTION.fullmatch(text)
    if not match:
        return None
    entry, first, page = match.groups()
    if first:
        first = next((c for c in companies if clean(c) == first), None)
        if not first:
            return None
    page = int(page or 1)
    route, title, prompt = "catalog", "中文年报目录", "选一家公司看业绩"
    if first:
        route, title, prompt = "picker", f"与{first}对比", "选择第二家公司"
    elif entry == "公司对比":
        route, title, prompt = "picker", "公司对比", "选择第一家公司"
    elif entry == "选择公司看风险":
        route, title, prompt = "picker", "经营风险", "选择有年报全文的公司"
    elif entry == "选择公司做解读":
        route, title, prompt = "picker", "深度解读", "选择有年报全文的公司"
    elif entry == "选择公司看趋势":
        route, title, prompt = "picker", "三年营收趋势", "选择公司"
    entries = []
    editions = {}
    for name in companies:
        years = finance.available_years(name)
        if not years or name == first:
            continue
        year = years[0]
        if first:
            if not set(years).intersection(finance.available_years(first)):
                continue
            query = f"{first}和{name}业绩对比"
        elif entry == "公司对比":
            query = f"与{name}对比选公司"
        elif entry == "选择公司看风险":
            if not finance.has_full_report(name, year):
                continue
            query = f"{name}{year}年年报披露的主要经营风险有哪些？请分点说明可能影响，区分风险与已发生的损失。"
        elif entry == "选择公司做解读":
            if not finance.has_full_report(name, year):
                continue
            query = f"{name}{year}年深度解读"
        elif entry == "选择公司看趋势":
            if not {year - 1, year - 2}.issubset(years):
                continue
            query = f"{name}{year}年近三年营业收入趋势"
        else:
            query = f"{name}{year}年业绩概览" if year-1 in years else f"{name}{year}年营业收入"
        entries.append({"label": name, "query": query})
        editions.setdefault(year, []).append(name)
    count = len(entries)
    if not count:
        return dict(route=route, status="chat", menu_title=title, menu_prompt="其他查询",
                    answer="当前没有符合条件的报告，可以先查看目录。",
                    menu_options=[{"label": "公司目录", "query": "有哪些公司"}])
    size = 12 if count <= 12 else _PAGE_SIZE
    pages = (count + size - 1) // size
    page = min(page, pages)
    visible = entries[(page-1)*size:page*size]
    if page > 1:
        visible.append({"label": "上一页", "query": f"{entry}第{page-1}页"})
    if page < pages:
        visible.append({"label": "下一页", "query": f"{entry}第{page+1}页"})
    if pages > 1:
        prompt += f" · {page}/{pages}"
    groups = [f"{y} 年报 · {'、'.join(names)}" for y, names in sorted(editions.items(), reverse=True)]
    if route == "catalog":
        answer = f"可以查 {count} 家公司，按最新收录年报分组。\n" + "\n".join(groups)
        if count > 12:
            answer = f"可以查 {count} 家公司。\n" + "、".join(o["label"] for o in visible if "页" not in o["label"])
        intro = f"已收录 {count} 家公司。选择公司查看营收、归母净利润和经营现金流。"
        rare = [f"{'、'.join(ns)}的最新年报为 {y} 年" for y, ns in editions.items() if y != max(editions)]
        if rare and count <= 12:
            intro += "\n" + "，".join(rare) + "。"
    else:
        if first:
            intro = f"已选定{first}。再选一家，按相同年份比较营收、归母净利润、净利率和经营现金流。"
        elif entry == "公司对比":
            intro = "先选两家公司。年报年份不同时，我会列出可以共同查询的年份。"
        elif entry == "选择公司看风险":
            intro = "我会查找年报里的风险说明，列出具体影响和原文。只收录摘要的公司已略过。"
        elif entry == "选择公司做解读":
            intro = "我会核对财务表和管理层的解释，梳理主业变化、利润与现金流，以及下一期值得跟踪的问题。"
        else:
            intro = "按同一份年报的三年列值计算，附原表和页码。"
        answer = intro + "\n" + "、".join(o["label"] for o in visible)
    return dict(route=route, status="chat", answer=answer, menu_title=title, menu_prompt=prompt,
                menu_intro=intro, menu_options=visible)


def _recent(history, companies):
    # A change of topic or an unrecognized name must break the chain.
    scopes = []
    for m in reversed(history):
        if m["role"] != "user":
            continue
        p = parse(m["content"], companies)
        if not p.companies or len(p.companies) > 2 or p.residual not in {
            "", "业绩", "业绩概览", "业绩怎么样", "经营情况", "净利润", "净利率", "经营风险", "怎么样"
        }:
            break
        scopes.append(p)
        if len(p.companies) == 2 or len({n for s in scopes for n in s.companies}) >= 2:
            break
    return scopes


def analysis_picker(query, history, companies, finance):
    """Do not guess which company a short qualitative follow-up after a comparison refers to."""
    text = clean(query).strip("。!?~")
    risk = re.fullmatch(r"(?:看看|说说|主要|经营|那|有哪些)*风险(?:有哪些|呢|如何)?", text)
    if not risk and text not in ("为什么", "为什么呢", "具体原因", "原因呢", "深度解读", "展开讲讲", "分析一下"):
        return None
    recent = _recent(history, companies)
    if not recent or len(recent[0].companies) != 2:
        return None
    last = recent[0]
    year = next(iter(last.years), last.report_year)
    options = []
    missing = []
    for company in last.companies:
        periods = finance.available_years(company)
        selected = year or (periods[0] if periods else None)
        if not selected or not finance.has_full_report(company, selected):
            missing.append(company)
            continue
        question = f"{company}{selected}年"
        if risk:
            question += "年报披露了哪些经营风险？请分别说明可能的影响。"
        elif text in ("为什么", "为什么呢", "具体原因", "原因呢") and len(last.metrics) == 1:
            question += f"{last.metrics[0]}变动的原因是什么？请核对年报披露。"
        else:
            question += "深度解读"
        options.append({"label": company, "query": question})
    answer = "刚才比较了" + "和".join(last.companies) + "。"
    if missing:
        answer += "当前缺少" + "、".join(missing) + (f" {year} 年的" if year else "的") + "年报全文。"
    if options:
        answer += "想先看哪家公司的" + ("经营风险？" if risk else "年报解读？")
    else:
        options = [{"label": "查看公司", "query": "有哪些公司"}]
    return dict(route="picker", status="clarification", menu_title="经营风险" if risk else "年报解读",
                menu_prompt="选择公司", answer=answer, menu_options=options)


def briefing_target(query, history, companies, finance):
    """Only recognize a whole, simple request. Preserve segment and period constraints for ReAct."""
    text = clean(query).strip("。!?~")
    if len(text) > 80:
        return None
    scope = parse(text, companies)
    if scope.metrics or scope.relative or len(scope.years) > 1 or len(scope.companies) > 1:
        return None
    if scope.companies:
        text = text.replace(clean(scope.companies[0]), "")
    text = re.sub(r"(?:19|20)\d\d年?(?:度)?", "", text)
    if not re.fullmatch(r"(?:请|帮我|给我|麻烦|能否|想看|看看|再|一下|这家(?:公司)?|它|的|最新|年报|公司|"
                        r"解读|分析|深入|深度|全面|经营|详细|说说|讲讲|展开|解读下|分析下|一下子|呢|吗|,)+", text):
        return None
    if not re.search("深度解读|深入分析|深度分析|经营分析|分析一下|解读|详细分析|展开讲讲|分析下|全面分析", text):
        return None
    year = next(iter(scope.years), scope.report_year)
    if scope.report_year and year != scope.report_year:
        return None
    if scope.companies:
        name = scope.companies[0]
    else:
        recent = _recent(history, companies)
        if not recent or len(recent[0].companies) != 1:
            return ("", None)
        prev = recent[0]
        name = prev.companies[0]
        year = year or next(iter(prev.years), prev.report_year)
    years = finance.available_years(name)
    return (name, year or years[0]) if years else None


def briefing_question(name, year):
    return (f"{name}{year}年经营分析。请用财务工具核对营业收入、归母净利润和经营现金流净额，"
            "并在本年度报告中检索管理层讨论和风险说明。只写三段，"
            "分别以“主业变化：”“利润与现金：”“值得跟踪：”开头。"
            "第一段用业务数据和公司披露解释主营变化；第二段说明利润和现金的差异；"
            "最后指出一个有证据的风险和可能的影响。只使用报告明确写出的因果和价格变化，"
            "不能从收入、销量同时增长推断价格也上涨。区分披露与推测。全文控制在230字以内。")


def contextualize(query, history, companies):
    """Resolve the pair in conversation order without importing a third company's facts."""
    text = clean(query).strip("。!?~")
    pair, single = _PAIR.match(text), _ONE.match(text)
    if not pair and not single:
        return query
    scopes = _recent(history, companies)
    if not scopes:
        return query
    if len(scopes[-1].companies) == 2 and all(n in scopes[-1].companies for s in scopes for n in s.companies):
        both = scopes[-1].companies
    else:
        ordered = list(dict.fromkeys(n for s in reversed(scopes) for n in s.companies))
        if len(ordered) != 2:
            return query
        both = tuple(ordered)
    rest = text[(pair or single).end():]
    if single:
        selected = both[int(single[1] in ("后者", "第二家"))]
    else:
        selected = "和".join(both)
    explicit = parse(rest, companies)
    if explicit.companies:
        return query
    years = {p.years[0] for p in scopes if len(p.years) == 1}
    if not explicit.years and not explicit.report_year and len(years) == 1 and not explicit.relative:
        selected += f"{years.pop()}年"
    if single and rest in ("", "呢"):
        p = scopes[0]
        rest = p.metrics[0] if len(p.metrics) == 1 else "业绩概览"
    return selected + rest


def comparison_plan(query, history, companies):
    text = clean(query).strip("。!?~")
    current = parse(text, companies)
    if current.op != "list" or current.metrics or len(current.years) > 1:
        return None
    if current.residual not in ("", "业绩", "业绩概览", "业绩情况", "综合", "经营情况", "财务表现"):
        return None
    names, years = current.companies, current.years
    if len(names) == 2 and (_COMPARISON.search(text) or current.residual in ("业绩", "业绩概览")):
        return Intent(names, REPORT_METRICS, years, current.report_year, "compare", "元", current.relative)
    recent = _recent(history, companies)
    if not recent:
        return None
    prev = recent[0]
    if (len(names) == 1 and re.match(r"^(?:再|那)?(?:和|与|跟)", text) and len(prev.companies) == 1
            and prev.residual in ("业绩概览", "业绩怎么样", "怎么样", "经营情况") and names != prev.companies):
        return Intent(prev.companies + names, REPORT_METRICS, years or prev.years[:1],
                      current.report_year, "compare", "元", current.relative)
    if (not names and len(prev.companies) == 2 and prev.residual in ("业绩", "业绩概览")
            and (years or current.relative)):
        return Intent(prev.companies, REPORT_METRICS, years or prev.years[:1],
                      current.report_year, "compare", "元", current.relative)
    return None
