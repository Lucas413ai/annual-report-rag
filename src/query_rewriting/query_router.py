"""
Query Router（自适应检索策略路由器）
====================================
根据问题类型，动态选择最优的检索策略组合。

为什么需要路由器？
  不同类型的问题，最优检索策略完全不同：
  - 人名题（"董事长是谁"）：关键词精确匹配就够了，HyDE 反而引入噪声
  - 财务数字题（"营业收入是多少"）：需要摘要页定向注入 + Dense 语义检索
  - 对比题（"哪家更高"）：需要按公司拆解检索（已有 ComparisonDecomposer）
  - 复杂推理题（"是否超过10%"）：需要完整 HyDE + Multi-Query 多角度召回

  如果所有问题都走同一条"全量管道"（HyDE + Multi-Query + 混合检索 + 摘要页注入），
  不仅浪费 API 调用（每题多花 2-3 秒 + token），还可能引入噪声降低精度。

设计原则：
  - 纯规则实现（正则 + 关键词），零 API 调用、零延迟
  - 返回策略配置 dict，由 RAGPipeline 读取并决定启用哪些组件
  - 向后兼容：如果路由器判断不了（返回 "general"），走原有全量管道
  - 中英文双语支持（中文年报 + ERC 英文年报）

面试讲解要点：
  "不同问题类型需要不同检索策略"是 RAG 工程化的核心思想。
  这体现了对 RAG 系统的深度理解——不是堆组件，而是按需编排。
"""

import re
import logging

logger = logging.getLogger(__name__)


# ============================================================
# 问题类型定义
# ============================================================

class QueryType:
    """问题类型枚举（用字符串常量而非 Enum，方便日志和序列化）"""
    SIMPLE_NAME = "simple_name"        # 人名/职务查询（"董事长是谁"）
    FINANCIAL_METRIC = "financial_metric"  # 财务数字查询（"营业收入是多少"）
    COMPARISON = "comparison"          # 多公司对比（"哪家更高"）
    COMPLEX = "complex"                # 复杂推理（"是否超过10%"）
    GENERAL = "general"                # 兜底：走全量管道


# ============================================================
# 策略配置模板
# ============================================================
# 每种问题类型对应一组策略开关：
#   use_hyde:            是否启用 HyDE（假设文档嵌入）
#   use_multi_query:     是否启用 Multi-Query（多角度拆解）
#   use_query_expander:  是否启用关键词扩展（增强 BM25）
#   inject_summary_page: 是否启用摘要页定向注入（财务指标题专用）
#   use_company_boost:   是否启用公司感知 RRF 加权
#
# 取值依据（基于评测实验）：
#   - 人名题：HyDE 生成的"假设文档"是散文体，与表格格式的人名数据语义距离远，
#     反而稀释了 BM25 的精确匹配优势。关掉 HyDE 省 1 次 API 调用 + 1 条噪声查询。
#   - 财务数字题：摘要页注入是核心（Q5 修复的关键），HyDE 也有帮助（语义匹配表格）。
#   - 对比题：走 ComparisonDecomposer 专用分支，不需要 HyDE/Multi-Query。
#   - 复杂推理题：需要所有组件协同（HyDE 提供语义锚点，Multi-Query 覆盖多角度）。

STRATEGY_PRESETS = {
    QueryType.SIMPLE_NAME: {
        "use_hyde": False,             # 人名题不需要假设文档
        "use_multi_query": False,      # 不需要多角度拆解（问题已经很明确）
        "use_query_expander": True,    # 关键词扩展有用（"董事长" → "董事 主席 法人"）
        "inject_summary_page": False,  # 人名不在摘要页
        "use_company_boost": True,     # 仍需公司加权（防止小公司被淹没）
    },
    QueryType.FINANCIAL_METRIC: {
        "use_hyde": True,              # HyDE 帮助匹配表格语义
        "use_multi_query": True,       # 多角度（"营业收入" + "营收" + "总收入"）
        "use_query_expander": True,    # BM25 同义词扩展
        "inject_summary_page": True,   # ★ 核心：摘要页定向注入
        "use_company_boost": True,     # 公司加权
    },
    QueryType.COMPARISON: {
        # 对比题走 ComparisonDecomposer 专用分支，这些开关不生效
        # （pipeline 里 is_comparison=True 时直接跳过改写和通用检索）
        "use_hyde": False,
        "use_multi_query": False,
        "use_query_expander": False,
        "inject_summary_page": False,
        "use_company_boost": False,
    },
    QueryType.COMPLEX: {
        "use_hyde": True,              # 复杂题需要 HyDE 提供语义锚点
        "use_multi_query": True,       # 多角度覆盖
        "use_query_expander": True,    # 关键词扩展
        "inject_summary_page": False,  # 复杂题不一定是财务指标
        "use_company_boost": True,     # 公司加权
    },
    QueryType.GENERAL: {
        # 兜底：全量管道（与路由器引入前的行为完全一致）
        "use_hyde": True,
        "use_multi_query": True,
        "use_query_expander": True,
        "inject_summary_page": True,   # 保守：默认开启（由 is_financial_metric_query 二次过滤）
        "use_company_boost": True,
    },
}


# ============================================================
# 分类规则（正则 + 关键词）
# ============================================================

# ── 中文模式 ──

# 人名/职务题：问"谁"、"是谁"、"姓名"
_CN_NAME_PATTERNS = [
    re.compile(r"是谁[？?]?$"),
    re.compile(r"(董事长|总经理|总裁|法人|监事长|秘书).*(是谁|姓名)"),
    re.compile(r"(谁).*(担任|出任|任职).*(董事长|总经理|总裁)"),
]

# 财务指标题：问具体数字
_CN_METRIC_KEYWORDS = [
    "营业收入", "营收", "净利润", "总资产", "净资产", "每股收益",
    "利润总额", "现金流", "营业总收入", "资产总额", "负债",
    "财务指标", "会计数据", "研发投入", "毛利率", "净利率",
    "归属", "股东", "权益",
]
# 财务题的句式特征：问"多少"、"几"、"金额"
_CN_METRIC_PATTERNS = [
    re.compile(r"多少[元万]?[？?]?$"),
    re.compile(r"(营业收入|净利润|总资产|净资产|收益).*是多少"),
]

# 复杂推理题：需要计算/判断
_CN_COMPLEX_PATTERNS = [
    re.compile(r"是否(超过|高于|低于|大于|小于|达到)"),
    re.compile(r"(增长|下降|变化).*(率|幅|比例)"),
    re.compile(r"占.*比例.*(是否|多少)"),
    re.compile(r"(是否|有没有).*(提交|发布|披露|辞职)"),
    re.compile(r"分别是谁"),  # 多人名题（需要多人检索）
]

# ── 英文模式（ERC 评测）──

_EN_NAME_PATTERNS = [
    re.compile(r"(who|which person).*(ceo|cfo|chairman|director|president)", re.I),
    re.compile(r"(ceo|cfo|chairman|director|president).*(name|who)", re.I),
]

_EN_METRIC_PATTERNS = [
    re.compile(r"what was the .*(revenue|income|assets|liabilities|equity|margin|cash flow)", re.I),
    re.compile(r"how (much|many).*(revenue|income|assets|spend|expense)", re.I),
    re.compile(r"(total|net|gross|free cash).*(revenue|income|assets|flow)", re.I),
]

_EN_COMPARISON_PATTERN = re.compile(
    r"which company had (a )?higher", re.I
)

_EN_COMPLEX_PATTERNS = [
    re.compile(r"(increase|decrease|change|growth).*(rate|percent|ratio)", re.I),
    re.compile(r"(did|does|was).*(exceed|surpass|more than|less than)", re.I),
]


class QueryRouter:
    """自适应检索策略路由器

    用法：
        router = QueryRouter()
        strategy = router.route("德明利的董事长是谁？")
        # strategy = {
        #     "query_type": "simple_name",
        #     "use_hyde": False,
        #     "use_multi_query": False,
        #     ...
        # }

    设计：
        - 无状态（不持有任何模型或索引引用），可安全共享
        - 分类优先级：comparison > simple_name > financial_metric > complex > general
          对比题最优先（因为有专用分支），人名题次之（最需要跳过 HyDE）
    """

    def __init__(self, lang: str = "zh"):
        """
        参数:
            lang: 语言，"zh" 用中文规则，"en" 用英文规则
        """
        self.lang = lang

    def route(self, query: str) -> dict:
        """对问题进行分类，返回策略配置。

        参数:
            query: 用户原始问题

        返回:
            {
                "query_type": str,       # 问题类型
                "use_hyde": bool,        # 是否启用 HyDE
                "use_multi_query": bool, # 是否启用 Multi-Query
                "use_query_expander": bool,
                "inject_summary_page": bool,
                "use_company_boost": bool,
            }
        """
        qtype = self._classify(query)
        strategy = STRATEGY_PRESETS[qtype].copy()
        strategy["query_type"] = qtype

        logger.info(
            f"  [QueryRouter] '{query[:40]}...' → {qtype} "
            f"(hyde={strategy['use_hyde']}, mq={strategy['use_multi_query']}, "
            f"summary={strategy['inject_summary_page']})"
        )
        return strategy

    def _classify(self, query: str) -> str:
        """核心分类逻辑（优先级：comparison > name > complex > metric > general）

        优先级设计依据：
        - comparison 最高：有专用检索分支，必须最先检测
        - name 次之：最需要跳过 HyDE（假设文档与表格人名语义距离远）
        - complex 在 metric 前：如果问题同时含指标关键词和复杂句式（如"研发占比是否超过10%"），
          说明核心意图是"判断/推理"而非"提取数字"，应走全量管道
        - metric：纯粹的"XX是多少"才走财务指标策略
        """

        # 1. 对比题（最高优先级，因为有专用检索分支）
        if self.lang == "en":
            if _EN_COMPARISON_PATTERN.search(query):
                return QueryType.COMPARISON
        else:
            # 中文对比题由 ComparisonDecomposer 在 pipeline 里检测，
            # 路由器不重复判断（避免两套逻辑不一致）
            pass

        # 2. 人名/职务题
        if self._is_name_query(query):
            return QueryType.SIMPLE_NAME

        # 3. 复杂推理题（在 metric 之前！）
        # "研发占比是否超过10%" 含指标关键词但核心是判断 → complex
        if self._is_complex_query(query):
            return QueryType.COMPLEX

        # 4. 财务指标题
        if self._is_metric_query(query):
            return QueryType.FINANCIAL_METRIC

        # 5. 兜底
        return QueryType.GENERAL

    def _is_name_query(self, query: str) -> bool:
        """判断是否为人名/职务查询"""
        patterns = _EN_NAME_PATTERNS if self.lang == "en" else _CN_NAME_PATTERNS
        return any(p.search(query) for p in patterns)

    def _is_metric_query(self, query: str) -> bool:
        """判断是否为财务数字查询"""
        if self.lang == "en":
            return any(p.search(query) for p in _EN_METRIC_PATTERNS)
        else:
            # 关键词匹配
            if any(kw in query for kw in _CN_METRIC_KEYWORDS):
                return True
            # 句式匹配（"是多少"）
            return any(p.search(query) for p in _CN_METRIC_PATTERNS)

    def _is_complex_query(self, query: str) -> bool:
        """判断是否为复杂推理题"""
        patterns = _EN_COMPLEX_PATTERNS if self.lang == "en" else _CN_COMPLEX_PATTERNS
        return any(p.search(query) for p in patterns)
