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
from unicodedata import normalize

# 只合并同一口径的中文指标，避免把扣非、归母和合并净利润混为一谈。
_GROUPS = (
    ("营业收入", "营业总收入", "营收", "营业(总)收入"),
    ("归母净利润", "归属于上市公司股东的净利润", "归属于母公司股东的净利润"),
    ("扣非归母净利润", "扣非净利润", "扣除非经常性损益后的归母净利润"),
    ("总资产", "资产总计", "资产总额"),
    ("经营现金流", "经营现金流净额", "经营活动产生的现金流量净额"),
    ("研发费用", "研究与开发费用"),
    ("基本每股收益", "每股基本收益"),
)


def build_metric_nospace(metric: str) -> str:
    """统一全角符号，消除年报表格抽取产生的换行和空格。"""
    return "".join(c for c in normalize("NFKC", metric or "").casefold() if c.isalnum())


METRIC_SYNONYMS = {build_metric_nospace(label): group for group in _GROUPS for label in group}


def build_metric_core_words(metric: str) -> list[str]:
    """切分并列指标，保留带有口径限定的完整名称。"""
    if build_metric_nospace(metric) in METRIC_SYNONYMS:
        return [build_metric_nospace(metric)]
    parts = re.split(r"[,，、和与及;；]+", metric or "")
    return [word for word in map(build_metric_nospace, parts) if len(word) >= 2]


def build_metric_keywords(metric: str) -> list[str]:
    """支持从简称到披露行、从披露行到简称的双向匹配。"""
    return list(dict.fromkeys(build_metric_nospace(alias)
                              for word in build_metric_core_words(metric)
                              for alias in METRIC_SYNONYMS.get(word, (word,))))


def metric_hits(block: dict, metric_kws: list[str]) -> int:
    text = build_metric_nospace(block.get("text", ""))
    return sum(word in text for word in metric_kws)


def matches_company(block: dict, company: str) -> bool:
    """公司归属只使用元数据，文中提及别家公司不等于属于该公司。"""
    name = normalize("NFKC", company or "").strip().casefold()
    return bool(name and normalize("NFKC", block.get("company") or "").strip().casefold() == name)


def child_matches_company(result: dict, company: str) -> bool:
    return matches_company(result, company)


def has_metric_data(block: dict, metric_nospace: str, metric_core_words: list[str]) -> bool:
    """优先选用同时包含指标和财务数字的段落，排除只出现年份的介绍。"""
    text = normalize("NFKC", block.get("text", ""))
    compact = build_metric_nospace(text)
    words = metric_core_words or ([metric_nospace] if metric_nospace else [])
    if not words or not all(any(build_metric_nospace(alias) in compact
                                for alias in METRIC_SYNONYMS.get(word, (word,))) for word in words):
        return False
    return bool(re.search(r"¥\s*\d|\d{1,3}(?:,\d{3})+|\d+\.\d|\d\s*(?:%|[万亿]?元)", text))
