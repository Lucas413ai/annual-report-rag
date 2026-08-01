"""
指标匹配工具函数（Metric Utils）
================================
对比题检索和 Rerank 共用的纯函数集合。

功能：
- 从指标短语中提取关键词（过滤停用词 + 补充同义词）
- 计算文本块中指标关键词的命中数
- 判断文本块是否属于某家公司
- 判断文本块是否包含指标的实际财务数据（关键词 + 数字双重验证）

这些函数被 rag_pipeline.py（通用 rerank 的公司保底逻辑）和
comparison.py（对比题专用检索/重排）共同调用，避免重复定义。
"""

import re

# ──────────────────────────────────────────────
# 停用词 & 同义词表
# ──────────────────────────────────────────────

# 停用词：这些词在指标短语中没有实际区分意义，提取关键词时过滤掉
STOPWORDS = {"a", "an", "the", "of", "in", "for", "and", "or", "to", "by"}

# 指标同义词表：把指标中的核心词扩展成同义变体，提高匹配召回率
# 例：metric="total assets" → 关键词 ["total", "assets"] → 扩展为 ["total", "assets", "asset"]
METRIC_SYNONYMS = {
    "equity": ["equity", "capital", "net worth"],
    "assets": ["assets", "asset"],
    "revenue": ["revenue", "revenues", "sales", "income", "turnover"],
    "income": ["income", "profit", "earnings"],
    "research": ["research", "r&d", "development"],
    "development": ["development", "r&d", "research"],
    "expenses": ["expenses", "expense", "costs", "expenditure"],
    # ★ 现金流相关（Q19 FCF 对比题修复）
    # "free cash flow" 通常不直接出现在报表行标签里，
    # 而是 Operating Cash Flow − CapEx，所以同义词要覆盖：
    #   现金流量表标题（cash flow / cash flows）
    #   经营活动现金流（operating activities / operating cash）
    #   资本支出（capital expenditure / capex）
    "cash": ["cash", "flow", "flows", "operating", "capex"],
    "flow": ["flow", "flows", "cash", "operating"],
    "free": ["free", "operating", "capex", "capital"],
    "capital": ["capital", "capex", "expenditure", "cash"],
    "expenditure": ["expenditure", "capex", "capital", "spending"],
    "operating": ["operating", "operations", "cash"],
}


# ──────────────────────────────────────────────
# 关键词提取
# ──────────────────────────────────────────────

def build_metric_keywords(metric: str) -> list[str]:
    """从指标短语中提取关键词列表（去停用词 + 补充同义词 + 去重）。

    例：
        "total assets" → ["total", "assets", "asset"]
        "research and development" → ["research", "development", "r&d"]

    参数:
        metric: 指标短语，如 "total assets"、"shareholders' equity"

    返回:
        去重后的关键词列表（全小写）
    """
    if not metric:
        return []
    kws = [
        w.lower().strip("'s")
        for w in metric.split()
        if w.lower() not in STOPWORDS and len(w) > 1
    ]
    # 补充同义词
    for kw in list(kws):
        if kw in METRIC_SYNONYMS:
            kws.extend(METRIC_SYNONYMS[kw])
    return list(set(kws))


def build_metric_nospace(metric: str) -> str:
    """把指标短语去掉所有非字母数字字符（用于粘连文本匹配）。

    年报表格经 PyMuPDF 提取后，空格常被吞掉：
      "Total Assets" → "Totalassets"
    所以匹配时把指标也去空格，再在去空格的文本中搜索。

    例："total assets" → "totalassets"
        "shareholders' equity" → "shareholdersequity"
    """
    if not metric:
        return ""
    return re.sub(r'[^a-z0-9]', '', metric.lower())


def build_metric_core_words(metric: str) -> list[str]:
    """提取指标中的核心实义词（长度>2，去停用词，去所有格）。

    用于粘连文本的宽松匹配：只要所有核心词都出现在文本中就算命中。
    比 build_metric_nospace 更宽松（允许中间夹杂其他字符）。
    """
    if not metric:
        return []
    return [
        w.lower().strip("'s")
        for w in metric.split()
        if w.lower() not in STOPWORDS and len(w) > 2
    ]


# ──────────────────────────────────────────────
# 文本块匹配判断
# ──────────────────────────────────────────────

def metric_hits(block: dict, metric_kws: list[str]) -> int:
    """计算文本块中指标关键词的命中数。

    参数:
        block: 包含 "text" 字段的文本块 dict
        metric_kws: 关键词列表（已经过 build_metric_keywords 处理）

    返回:
        命中的关键词个数（0 表示完全不相关）
    """
    if not metric_kws:
        return 0
    text_lower = block.get("text", "").lower()
    return sum(1 for kw in metric_kws if kw in text_lower)


def matches_company(block: dict, company: str) -> bool:
    """判断文本块（父块）是否属于指定公司。

    先查 company 字段（元数据），再查文本内容（公司名可能出现在正文里）。
    """
    comp_lower = company.lower()
    if comp_lower in block.get("company", "").lower():
        return True
    return comp_lower in block.get("text", "").lower()


def child_matches_company(result: dict, company: str) -> bool:
    """判断检索结果（子块）是否属于指定公司。

    与 matches_company 类似，但额外支持"公司名首词匹配"：
    有些子块的 company 字段为空，但文本中提到了公司名的核心词。
    例：company="MITSUI O.S.K. LINES"，文本中出现 "mitsui" 也算匹配。
    """
    comp_lower = company.lower()
    if comp_lower in result.get("company", "").lower():
        return True
    # 取公司名中长度>3 的词，用第一个做文本匹配
    name_parts = [w for w in company.split() if len(w) > 3]
    if name_parts:
        key_word = name_parts[0].lower()
        if key_word in result.get("text", "").lower():
            return True
    return False


def has_metric_data(block: dict, metric_nospace: str,
                    metric_core_words: list[str]) -> bool:
    """检查块是否包含指标的实际财务数据。

    必须同时满足两个条件：
    1. 包含指标关键词（去空格匹配处理粘连文本，如 "Totalassets"）
    2. 包含财务数字（$1,234 / ¥1,234 / 1,234,567 / 123.4 等）

    为什么需要条件2？
    散文页经常提到 "total assets" 等词但没有具体数字。
    只有真正的财务报表页才同时有指标词和数字。

    参数:
        block: 文本块 dict（必须有 "text" 字段）
        metric_nospace: build_metric_nospace() 的输出
        metric_core_words: build_metric_core_words() 的输出

    返回:
        True = 这个块确实包含该指标的财务数据
    """
    text = block.get("text", "")
    text_nospace = re.sub(r'[^a-z0-9]', '', text.lower())

    # 条件1：指标关键词匹配（去空格后搜索）
    has_keyword = False
    if metric_nospace and len(metric_nospace) >= 6:
        if metric_nospace in text_nospace:
            has_keyword = True
    if not has_keyword and metric_core_words and len(metric_core_words) >= 2:
        if all(w in text_nospace for w in metric_core_words):
            has_keyword = True
    if not has_keyword:
        return False

    # 条件2：必须包含财务数字
    # 匹配：$1,234.5 / ¥1,234 / 1,234,567（千分位） / 123.4（小数）
    has_numbers = bool(
        re.search(r'[\$¥€£]\s*[\d,]+\.?\d*', text) or
        re.search(r'\d{1,3}(?:,\d{3})+', text) or
        re.search(r'\d+\.\d', text)
    )
    return has_numbers
