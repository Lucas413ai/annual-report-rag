"""
Comparison Query Decomposer（对比题查询拆解）
=============================================
检测"哪家公司 X 更高"类型的对比题，把整句查询拆解成
针对每家公司的聚焦子查询，确保每家公司的数据都被检索到。

为什么需要这个模块？
- 对比题如 "Which company had higher total assets: A, B or C in FY2021?"
- 直接用整句检索，向量/BM25 会被某一家公司的数据"刷屏"，
  另一家公司的关键财务数据压根没被召回 → LLM 巧妇难为无米之炊。
- 解法（RAG 经典策略 Query Decomposition）：
  拆解成 "A total assets 2021"、"B total assets 2021"、"C total assets 2021"，
  分别检索后合并，强制保证每家公司都有上下文在场。

设计要点：
- 纯规则（正则）实现，零 API 调用、零延迟。
  因为 ERC 对比题格式高度规整：公司名在双引号内、指标紧跟 higher、
  年份在 fiscal year 后，正则 100% 可靠。
- 只在确认是对比题时才生效，其他题型完全不受影响。
"""

import re


class ComparisonDecomposer:
    """对比题检测与查询拆解器"""

    def __init__(self):
        # 公司名：双引号内的内容（ERC 题目格式固定，如 "MITSUI O.S.K. LINES"）
        self._company_pattern = re.compile(r'"([^"]+)"')
        # 指标：higher（可带 a/an/the）之后，直到冒号 : 或逗号+引号 ," 为止
        # 例：higher shareholders' equity: ... → 提取 shareholders' equity
        self._metric_pattern = re.compile(
            r'higher\s+(?:a\s+|an\s+|the\s+)?(.+?)(?::|,\s*")',
            re.IGNORECASE,
        )
        # 年份：fiscal year 后的 4 位数字
        self._year_pattern = re.compile(r'fiscal\s+year\s+(\d{4})', re.IGNORECASE)

    def detect(self, query: str) -> dict:
        """
        检测是否为对比题，并提取结构化信息。

        参数:
            query: 用户原始问题

        返回:
            {
                "is_comparison": bool,        # 是否为对比题
                "companies": list[str],       # 参与对比的公司名列表
                "metric": str,                # 对比的指标（如 total assets）
                "year": str,                  # 财年（如 2021，可能为空）
                "per_company_queries": list,  # 按公司拆解的子查询
            }
        """
        companies = self._company_pattern.findall(query)

        metric_match = self._metric_pattern.search(query)
        metric = metric_match.group(1).strip() if metric_match else ""
        # 清理末尾残留标点（正则可能多抓到逗号/冒号）
        metric = re.sub(r'[,:;]+$', '', metric).strip()

        year_match = self._year_pattern.search(query)
        year = year_match.group(1) if year_match else ""

        # 判定：至少两家公司 + 抽到了指标，才算对比题
        is_comparison = len(companies) >= 2 and bool(metric)

        # 为每家公司生成一条聚焦子查询：公司名 + 指标 + 年份
        # 这种查询向量/关键词都高度聚焦于"该公司的这个指标"，
        # 比整句查询更能精准召回每家公司的财务数据。
        per_company_queries = []
        if is_comparison:
            for c in companies:
                q = f"{c} {metric} {year}".strip() if year else f"{c} {metric}".strip()
                per_company_queries.append(q)

        return {
            "is_comparison": is_comparison,
            "companies": companies,
            "metric": metric,
            "year": year,
            "per_company_queries": per_company_queries,
        }
