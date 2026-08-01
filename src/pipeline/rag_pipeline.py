"""
RAG 管道（RAG Pipeline）
=========================
端到端 RAG 流程编排器，将各个组件串成一条完整的处理链。

完整实现（Phase 5 + Phase 6 + Phase 7）：
  用户问题 → Query 改写 → 混合检索 → RRF 融合 → Small-to-Big 扩展 → Rerank 重排序 → LLM 生成答案

使用方式：
    pipeline = RAGPipeline(use_rewrite=True)

    # 只检索（不生成答案，速度快）
    result = pipeline.search("德明利2024年营业收入是多少")

    # 端到端问答（检索 + 生成带引用的答案）
    answer = pipeline.ask("德明利2024年营业收入是多少")
    print(answer["answer"])  # "15.6亿元[1]"

设计思路：
- 各组件延迟加载（Lazy Init），只在第一次调用时初始化，避免不必要的资源占用
- 每个步骤独立成方法，方便调试和单元测试
"""
import time
import logging
from typing import Optional

from src.config import HYBRID_TOP_K, RERANK_TOP_N
from src.pipeline.comparison import comparison_retrieval, comparison_rerank
from src.pipeline.metric_utils import (
    build_metric_keywords,
    metric_hits,
    matches_company,
)
from src.query_rewriting.query_router import QueryRouter, QueryType

# 获取本模块的 logger
logger = logging.getLogger(__name__)


# ============================================================
# 摘要页加权配置（★ 针对中文评测 ref 偏低的修复 —— 方案1）
# ============================================================
# 问题背景：
#   问"营业收入/净利润/总资产"等财务指标时，年报里同一数据会出现在两处：
#     (a) 报告前部的"主要会计数据和财务指标"摘要小节（权威披露位置）
#     (b) 报告中后部的"合并利润表/资产负债表"详细报表
#   Cross-Encoder rerank 往往给详细报表更高分（表格信息密集），导致 LLM
#   引用了详细报表页，而评测标准答案要的是摘要页 → 引用扣分。
#
# 修复思路：
#   rerank 之后、最终排序之前，识别出"摘要页父块"并给它加一个小幅分数，
#   把它顶到上下文列表最前面，LLM 自然就会引用摘要页。
#
# 为什么用关键词而不是页码硬编码：
#   验证过 5 家公司的摘要页全部同时含"主要会计数据"+"财务指标"两个词，
#   且只出现在期望的那一页（指南针 page78 也含"主要会计数据"但那是审计报告
#   里的重复提及，用"页码<阈值"过滤掉）。关键词识别可泛化到任意年报。

# 触发加权的财务指标关键词（问题里出现这些词才认为是财务指标题）
FINANCIAL_METRIC_TRIGGERS = [
    "营业收入", "营收", "净利润", "总资产", "净资产", "财务指标",
    "会计数据", "每股收益", "利润总额", "现金流", "营业总收入",
    "归属", "股东", "资产总额", "负债",
]

# 摘要页指纹：父块文本同时含这两个词才视为"主要会计数据"摘要节
SUMMARY_SIGNATURE_TERMS = ["主要会计数据", "财务指标"]

# 摘要页页码上限：只有页码小于此值的才算"前部摘要区"，
# 过滤掉审计报告中后部对"主要会计数据"的重复提及
SUMMARY_MAX_PAGE = 30

# 加权幅度：给摘要页父块的 rerank_score 加上这个值。
# 取值依据：摘要页与详细页的 rerank 分差通常在 0.005~0.01，
# 加 0.08 足以稳定反超，又不会大到扭曲真正无关页面的排序。
SUMMARY_BOOST = 0.08

# ============================================================
# 公司感知 RRF 加权配置（★ 修复小公司块被大公司淹没的问题）
# ============================================================
# 问题背景：
#   知识库中各公司子块数量差异巨大（最少 69 块 vs 最多 897 块）。
#   Multi-Query 改写会把"威胜信息研发投入占比"拆成泛化子查询（丢失公司名），
#   跨查询 RRF 融合时，块多的大公司天然占优 → 小公司的关键页被挤出 top-K。
#
# 修复思路：
#   从原始问题中提取公司名（纯正则，不依赖词表），如果该公司在索引中存在，
#   则给属于它的子块 RRF 分数乘以一个系数，保证它不被淹没。
#
# 为什么是"软加权"而不是"硬过滤"：
#   - N/A 题（贵州茅台/比亚迪）：公司不在索引中 → 加权无效 → 防幻觉正常工作
#   - 对比题：走专门分支，不经过这里
#   - 公司名提取失败：返回 None → 不加权 → 退化为原始行为
#
# 取值依据：
#   威胜块 RRF 分约 0.012~0.027，其他公司 top 块约 0.03。
#   乘以 2.5 后：0.012×2.5=0.030, 0.027×2.5=0.068 → 稳定进入 top-K 前列，
#   又不至于完全压过真正无关的页面（RRF 分 0.03 以下的噪声块仍排不上来）。
COMPANY_RRF_BOOST = 2.5


def is_financial_metric_query(query: str) -> bool:
    """判断问题是否是"财务指标类"问题（营业收入/净利润/总资产等）。

    只有这类问题才需要把引用导向"主要会计数据"摘要页；
    人名题（董事长/总经理）、是否题等不需要，避免误伤。

    参数:
        query: 用户问题
    返回:
        True 表示是财务指标题，应启用摘要页加权
    """
    return any(kw in query for kw in FINANCIAL_METRIC_TRIGGERS)


def is_summary_page(block: dict) -> bool:
    """判断一个父块是否属于"主要会计数据和财务指标"摘要节。

    双重判定（必须同时满足）：
      1. 文本同时含"主要会计数据"和"财务指标"两个指纹词
      2. 页码在报告前部（min(page_nums) < SUMMARY_MAX_PAGE），
         排除审计报告后部对这些词的重复提及

    参数:
        block: 父块 dict，需含 "text" 和 "page_nums" 字段
    返回:
        True 表示这是前部的财务摘要页
    """
    text = block.get("text", "")
    if not all(term in text for term in SUMMARY_SIGNATURE_TERMS):
        return False
    pages = block.get("page_nums", [])
    min_page = min(pages) if pages else 999
    return min_page < SUMMARY_MAX_PAGE


def _extract_company_name(query: str) -> str | None:
    """从中文年报问题中提取公司名。

    中文年报问题的通用句式：
      "{公司名}本报告期末的总资产是多少元？"
      "{公司名}本报告期的研发投入占营业收入比例是否超过10%？"
      "{公司名}的董事长是谁？"

    提取策略（纯正则，不依赖外部词表，泛化到任意公司名）：
      取问题开头到第一个"分隔词"之前的部分作为公司名。
      分隔词 = 本报告 / 本期 / 的 / 在 / 是否 / 有 / 近 等常见中文问题结构词。

    返回:
        公司名字符串（如 "德明利"），提取失败返回 None。
    """
    # 常见的问题结构分隔词（公司名后面紧跟的第一个词）
    # 按长度降序排列，优先匹配更长的（避免"本"被误切）
    _SEPARATORS = [
        "本报告期末", "本报告期内", "本报告期", "本报告",
        "本期期末", "本期内", "本期",
        "近三年", "最近", "在报告",
        "的", "在", "是否", "有", "近",
    ]
    for sep in _SEPARATORS:
        idx = query.find(sep)
        if idx > 0:  # 公司名至少 1 个字符
            candidate = query[:idx].strip()
            # 过滤：公司名通常 2~10 个字符，且不含问号/逗号等标点
            if 2 <= len(candidate) <= 10 and not any(c in candidate for c in "？?，,、。"):
                return candidate
    return None


class RAGPipeline:
    """端到端 RAG 管道

    编排 Query 改写 → 混合检索 → 上下文扩展 → ...（后续阶段）

    属性:
        use_rewrite (bool): 是否启用 Query 改写
        top_k (int): 最终返回的父块数量
        _hybrid_retriever: 混合检索器（延迟加载）
        _context_expander: 上下文扩展器（延迟加载）
        _hyde: HyDE 改写器（延迟加载）
        _multi_query: MultiQuery 改写器（延迟加载）
        _query_expander: 关键词扩展器（延迟加载）
    """

    def __init__(self, use_rewrite: bool = True, top_k: int = None,
                 index_dir=None, lang: str = "zh", thinking: bool = False):
        """
        初始化 RAG 管道。

        参数:
            use_rewrite: 是否启用 Query 改写（HyDE + Multi-Query + 关键词扩展）
                         设为 False 可跳过 API 调用，适合快速测试
            top_k: 最终返回多少条父块上下文（默认 RERANK_TOP_N=8）
            index_dir: 索引目录（默认 None 用中文索引；ERC 评测传 ERC_INDEX_DIR）
            lang: 语言，"zh"=中文，"en"=英文（影响 BM25 分词和 Prompt 语言）
            thinking: 是否让答案生成器开启 DeepSeek 思考模式（默认 False）。
                      开启后 LLM 会先推理再作答，引用判断更精准，但成本更高、更慢。
                      透传给 QAGenerator。
        """
        self.use_rewrite = use_rewrite
        self.top_k = top_k or RERANK_TOP_N
        self.index_dir = index_dir  # None = 默认中文索引
        self.lang = lang
        self.thinking = thinking

        # 各组件初始为 None，第一次使用时才加载（延迟初始化）
        self._embedder = None          # BGE-M3 多语言模型，中英文共享，切换语言不重加载
        self._hybrid_retriever = None
        self._context_expander = None
        self._reranker = None
        self._hyde = None
        self._multi_query = None
        self._query_expander = None
        self._qa_generator = None  # Phase 7: LLM 答案生成器
        self._comparison_decomposer = None  # 对比题查询拆解器（纯正则，无状态）
        self._query_router = QueryRouter(lang=lang)  # ★ 自适应策略路由器（纯正则，零开销）

        logger.info(f"[RAGPipeline] 初始化完成 (rewrite={use_rewrite}, top_k={self.top_k})")

    # ──────────────────────────────────────────────
    # 对外接口（Public API）
    # ──────────────────────────────────────────────

    def search(self, query: str) -> dict:
        """
        完整检索管道：改写 → 检索 → 扩展。

        这是最常用的入口，会调用 DeepSeek API 做 Query 改写，
        然后执行混合检索（稠密+BM25+RRF），最后做 Small-to-Big 扩展。

        参数:
            query: 用户自然语言问题

        返回:
            dict {
                "query": str,                  # 原始问题
                "queries_used": list[str],     # 改写后的所有查询
                "hyde_doc": str|None,          # HyDE 生成的假设文档
                "child_results": list[dict],   # 混合检索命中的子块
                "parent_contexts": list[dict], # Small-to-Big 扩展后的父块（最终上下文）
                "total_time": float,           # 总耗时（秒）
                "timing": dict,                # 各步骤耗时明细
            }
        """
        total_start = time.time()
        timing = {}

        logger.info(f"[RAGPipeline] 开始检索: '{query[:60]}...'")

        # ── Step 0: 对比题检测（纯正则，零成本）──
        # 对比题"哪家公司 X 更高：A,B,C"直接用整句检索，会被某家公司刷屏，
        # 导致另一家公司数据漏召回。这里先检测，命中后走"按公司拆解检索"分支。
        decomp = self._get_decomposer().detect(query)
        is_comparison = decomp["is_comparison"]
        comparison_companies = decomp["companies"] if is_comparison else []
        if is_comparison:
            logger.info(
                f"  [对比题] 检测到 {len(comparison_companies)} 家公司对比: "
                f"{comparison_companies}, 指标={decomp['metric']!r}"
            )

        # ── Step 0.5: 自适应策略路由（纯正则，零开销）──
        # 路由器根据问题类型返回策略开关，决定后续哪些组件启用。
        # 对比题已有专用分支（ComparisonDecomposer），路由器不干预。
        if is_comparison:
            strategy = {"query_type": QueryType.COMPARISON,
                        "use_hyde": False, "use_multi_query": False,
                        "use_query_expander": False,
                        "inject_summary_page": False, "use_company_boost": False}
        else:
            strategy = self._query_router.route(query)

        # ── Step 1: Query 改写（根据策略选择性启用）──
        rewrite_start = time.time()
        if is_comparison:
            # 对比题分支：用按公司的聚焦子查询替代整句改写。
            # 每家公司一条 "{公司} {指标} {年份}"，强制为每家公司召回数据。
            # 再附上原始问题本身（兼顾整体语义），跳过 LLM 改写（省 API、更快）。
            queries = decomp["per_company_queries"] + [query]
            hyde_doc = None
            logger.info(f"  Step 1 对比题拆解: {len(queries)} 条子查询（跳过LLM改写）")
        else:
            # ★ 非对比题：根据路由策略选择性启用改写组件
            queries, hyde_doc = self._run_query_rewriting(
                query, strategy=strategy
            )
            logger.info(f"  Step 1 改写完成: {len(queries)} 条查询 ({time.time()-rewrite_start:.1f}s)")
        timing["rewrite"] = time.time() - rewrite_start

        # ── Step 2: 混合检索 + RRF ──
        search_start = time.time()
        if is_comparison:
            # ★ 对比题专用：分司独立检索，每家公司保底配额
            # 问题根因：所有子查询混在一起做跨查询 RRF 时，文档短/关键词密集的
            # 小公司（如 ENRG 60页）会霸占 Top-40，大公司（MITSUI 200+页）被淹没。
            # 解法：每家公司的子查询独立跑混合检索，各取 PER_COMPANY_QUOTA 条，
            # 再合并去重。保证每家公司在候选池中有公平的代表。
            child_results = self._run_comparison_retrieval(
                decomp["per_company_queries"], query,
                comparison_companies=comparison_companies,
                metric=decomp["metric"],
            )
        else:
            child_results = self._run_hybrid_retrieval(queries)
            # ★ 公司感知 RRF 加权（仅非对比题，且策略允许时）
            # 从原始问题提取公司名 → 给属于它的子块加分 → 防止小公司被淹没
            if strategy.get("use_company_boost", True):
                child_results = self._apply_company_boost(child_results, query)
        timing["retrieval"] = time.time() - search_start
        logger.info(f"  Step 2 检索完成: {len(child_results)} 子块 ({timing['retrieval']:.1f}s)")

        # ── Step 3: Small-to-Big 上下文扩展 ──
        expand_start = time.time()
        parent_contexts = self._run_context_expansion(child_results)
        timing["expansion"] = time.time() - expand_start
        logger.info(f"  Step 3 扩展完成: {len(parent_contexts)} 父块 ({timing['expansion']:.2f}s)")

        # ── Step 3.5: 财务指标题 → 摘要页定向注入（仅非对比题，且策略允许时）──
        # 根因：摘要页（"主要会计数据"表）在 dense/BM25 检索中经常完全不被命中
        # （表格文本与问题的语义距离远于散文段落），导致 LLM 只能看到详细报表页，
        # 可能混淆"流动资产合计"和"资产总计"等易混指标。
        # 修复：从全量父块索引中按"公司 + 摘要页指纹 + 指标关键词"定向查找，
        # 注入候选池参与 rerank。与旧 Solution A 的区别：旧方案从已检索池中捞
        # （池里根本没有），新方案从全量索引中捞。
        if not is_comparison and strategy.get("inject_summary_page", True):
            parent_contexts = self._inject_metric_summary(parent_contexts, query)

        # ── Step 4: Rerank 重排序（Cross-Encoder 精排）──
        rerank_start = time.time()
        if is_comparison:
            # ★ 对比题：按公司分别 rerank，再均匀分配槽位
            # 根因：全局 rerank 会让某家公司（如 ENRG 0.95+）霸占所有槽位，
            # 其他公司的财务数据被挤掉 → LLM 看不到就没法比较。
            # 解法：每家公司的块独立精排，各分配 top_k/N 个槽位。
            parent_contexts = self._run_comparison_rerank(
                parent_contexts, query,
                companies=comparison_companies,
                metric=decomp["metric"],
            )
        else:
            # ★ 传入 backup_pool=parent_contexts（完整 pre-rerank 父块池），
            # 让摘要页补捞逻辑能在 top-k 没有摘要页时从全量池中定向补入。
            # 注意：_run_rerank 内部会在原 dict 上追加 rerank_score 并排序，
            # 但不会截断 backup_pool 本身（只截断返回值），所以传原列表是安全的。
            parent_contexts = self._run_rerank(
                parent_contexts, query, backup_pool=parent_contexts
            )
        timing["rerank"] = time.time() - rerank_start
        logger.info(f"  Step 4 重排完成: {len(parent_contexts)} 父块 ({timing['rerank']:.2f}s)")

        timing["total"] = time.time() - total_start

        # _run_rerank 内部已截取 Top-N，这里直接使用
        top_parents = parent_contexts
        logger.info(f"[RAGPipeline] 完成: {len(top_parents)} 父块, 总耗时 {timing['total']:.1f}s")

        return {
            "query": query,
            "queries_used": queries,
            "hyde_doc": hyde_doc,
            "child_results": child_results,
            "parent_contexts": top_parents,
            "total_time": timing["total"],
            "timing": timing,
            "is_comparison": is_comparison,
            "comparison_companies": comparison_companies,
        }

    def search_simple(self, query: str) -> dict:
        """
        简化检索管道（不调用 API，跳过 Query 改写）。

        适合快速测试或不需要改写的简单问题。

        参数:
            query: 用户自然语言问题

        返回:
            与 search() 相同的 dict 结构
        """
        total_start = time.time()
        timing = {}

        logger.info(f"[RAGPipeline] 简化检索: '{query[:60]}...'")

        # 跳过改写，直接用原始 query
        timing["rewrite"] = 0

        # 混合检索
        search_start = time.time()
        child_results = self._run_hybrid_retrieval([query])
        timing["retrieval"] = time.time() - search_start

        # Small-to-Big 扩展
        expand_start = time.time()
        parent_contexts = self._run_context_expansion(child_results)
        timing["expansion"] = time.time() - expand_start

        # Rerank 重排序
        rerank_start = time.time()
        parent_contexts = self._run_rerank(parent_contexts, query)
        timing["rerank"] = time.time() - rerank_start

        timing["total"] = time.time() - total_start
        top_parents = parent_contexts

        logger.info(f"[RAGPipeline] 简化检索完成: {len(top_parents)} 父块, {timing['total']:.1f}s")

        return {
            "query": query,
            "queries_used": [query],
            "hyde_doc": None,
            "child_results": child_results,
            "parent_contexts": top_parents,
            "total_time": timing["total"],
            "timing": timing,
        }

    # ══════════════════════════════════════════════
    # Phase 6：Rerank 重排序
    # ══════════════════════════════════════════════

    def _get_decomposer(self):
        """延迟加载对比题拆解器（纯正则，无模型、无状态，加载极快）。"""
        if self._comparison_decomposer is None:
            from src.query_rewriting.comparison_decomposer import ComparisonDecomposer
            self._comparison_decomposer = ComparisonDecomposer()
            logger.debug("  ComparisonDecomposer 已加载")
        return self._comparison_decomposer

    def _run_comparison_rerank(self, parent_contexts: list[dict], query: str,
                                companies: list[str], metric: str = "") -> list[dict]:
        """对比题专用 Rerank（薄封装，核心逻辑见 comparison.comparison_rerank）。

        按公司分别精排 + 指标数据强制选入，避免 Cross-Encoder 给表格页低分
        导致选出来的全是散文页。
        """
        # 确保 reranker 已加载
        if self._reranker is None:
            from src.reranker import CrossEncoderReranker
            self._reranker = CrossEncoderReranker()

        return comparison_rerank(
            reranker=self._reranker,
            parent_contexts=parent_contexts,
            query=query,
            companies=companies,
            metric=metric,
            top_k=self.top_k,
        )

    def _run_rerank(self, parent_contexts: list[dict], query: str,
                    comparison_companies: list[str] = None,
                    backup_pool: list[dict] = None,
                    metric: str = "") -> list[dict]:
        """
        对父块候选集进行 Cross-Encoder 重排序 + 页面多样性保障 + 公司多样性保障。

        公司多样性（★ 指标感知版）：
        - 为每家公司保留 1 个槽位，但**优先选包含指标关键词的块**
        - 例：对比 "total assets" 时，优先选含 "total assets" 的资产负债表页，
          而不是 rerank 分数更高但内容是"船队规模"的页面

        参数:
            parent_contexts: Small-to-Big 扩展后的父块列表
            query: 用户原始问题
            comparison_companies: 对比题参与的公司名列表
            backup_pool: 完整 pre-rerank 父块池（用于强制补位）
            metric: 对比指标（如 "total assets"）
        """
        # 延迟加载 Reranker 模型
        if self._reranker is None:
            from src.reranker import CrossEncoderReranker
            self._reranker = CrossEncoderReranker()
            logger.debug("  CrossEncoderReranker 已加载")

        # ── 构建指标关键词（用于公司保底时优先选财务数据块）──
        # 统一使用 metric_utils 的工具函数（停用词表 + 同义词表 + 去重）
        metric_kws = build_metric_keywords(metric)

        def _metric_hits(block: dict) -> int:
            """计算块中指标关键词命中数（闭包绑定 metric_kws）"""
            return metric_hits(block, metric_kws)

        def _matches_company(block: dict, comp: str) -> bool:
            return matches_company(block, comp)

        # 先拿比 top_k 更多的候选
        # ★ 对比题用更大的候选池（公司数×每公司保底），防止某家公司霸占所有槽位
        if comparison_companies:
            extended_n = max(self.top_k + 4, len(comparison_companies) * 8)
        else:
            extended_n = self.top_k + 4
        ranked = self._reranker.rerank(query, parent_contexts, top_n=extended_n)

        # ── 公司多样性保障（★ 指标感知版，每公司 2 槽位）──
        # 槽位 A：按（指标命中, rerank分数）选 → 抓财务表格页
        # 槽位 B：按 rerank 分数选 → 抓语义最相关页
        # 两个槽位互补：表格页 rerank 分低但有关键数据，散文页 rerank 分高但可能没数字
        SLOTS_PER_COMPANY = 2
        company_reserved = []
        remaining = list(ranked)
        missing_companies = []
        if comparison_companies:
            for comp in comparison_companies:
                candidates = [p for p in remaining if _matches_company(p, comp)]
                if not candidates:
                    missing_companies.append(comp)
                    continue
                picked = []
                # 槽位 A：指标优先
                by_metric = sorted(
                    candidates,
                    key=lambda p: (_metric_hits(p), p.get("rerank_score", 0)),
                    reverse=True,
                )
                picked.append(by_metric[0])
                # 槽位 B：rerank 优先（排除已选的）
                by_rerank = sorted(
                    [p for p in candidates if p is not by_metric[0]],
                    key=lambda p: p.get("rerank_score", 0),
                    reverse=True,
                )
                if by_rerank:
                    picked.append(by_rerank[0])
                for p in picked:
                    company_reserved.append(p)
                    remaining.remove(p)
                logger.debug(
                    f"  [公司保底] {comp}: 候选{len(candidates)}个, "
                    f"选中{len(picked)}个: "
                    f"A(指标)={picked[0].get('page_nums',[])} "
                    f"hits={_metric_hits(picked[0])} "
                    f"B(rerank)={picked[1].get('page_nums',[]) if len(picked)>1 else 'N/A'}"
                )
            if missing_companies:
                logger.debug(f"  [公司保底] 缺少: {missing_companies}")

        # ── 页面多样性保障（所有题通用）──
        SUMMARY_PAGE_THRESHOLD = 20  # 前 20 页视为"摘要区"

        summary_candidates = []
        for p in remaining:
            pages = p.get("page_nums", [])
            min_page = min(pages) if pages else 999
            if min_page < SUMMARY_PAGE_THRESHOLD:
                summary_candidates.append(p)

        # 组装最终 Top-N：
        # 1. 公司保底槽位（对比题）优先占用
        # 2. 摘要页保底（最多 2 个）
        # 3. 剩余名额按 rerank 分数填充
        used = set(id(p) for p in company_reserved)
        max_summary_slots = min(2, len(summary_candidates))
        summary_picks = [p for p in summary_candidates[:max_summary_slots]
                         if id(p) not in used]
        for p in summary_picks:
            used.add(id(p))

        # 剩余名额：从所有未选候选里按分数排序补充
        fill_slots = self.top_k - len(company_reserved) - len(summary_picks)
        pool = [p for p in ranked if id(p) not in used]
        pool.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        fill_picks = pool[:max(fill_slots, 0)]

        final = company_reserved + summary_picks + fill_picks

        # ── ★ 强制补位（D）：对比题中 Rerank 候选里完全缺失的公司 ──
        # 场景：MITSUI 200+ 页年报，财务数据在检索阶段就被小公司挤出候选池，
        # Rerank 候选中根本没有 MITSUI 的块 → 保底也保不住。
        # 解法：从 backup_pool（完整 pre-rerank 父块池）中找到该公司分数最高的块，
        # 强制塞入最终结果，替换掉分数最低的非保底块。
        if missing_companies and backup_pool:
            used_ids = set(id(p) for p in final)
            for comp in missing_companies:
                # ★ 在 backup_pool 中找该公司的块，按（指标命中, rrf分数）选最佳
                comp_blocks = [
                    p for p in backup_pool
                    if id(p) not in used_ids and _matches_company(p, comp)
                ]
                if not comp_blocks:
                    continue
                comp_blocks.sort(
                    key=lambda p: (_metric_hits(p), p.get("best_rrf_score", 0)),
                    reverse=True,
                )
                best_block = comp_blocks[0]
                if best_block is not None:
                    # 给补位的块一个虚拟 rerank_score（用 rrf_score 代替，
                    # 让它排在末尾但不影响整体排序逻辑）
                    best_block["rerank_score"] = best_block.get("best_rrf_score", 0)
                    # 替换 final 中分数最低的非保底块
                    final.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
                    # 找到分数最低且不是公司保底槽位的块
                    reserved_ids = set(id(p) for p in company_reserved)
                    replaced = False
                    for i in range(len(final) - 1, -1, -1):
                        if id(final[i]) not in reserved_ids:
                            logger.debug(
                                f"  [强制补位] {comp} → 替换分数最低的块 "
                                f"(score={final[i].get('rerank_score', 0):.4f}), "
                                f"补入 pages={best_block.get('page_nums',[])}"
                            )
                            final[i] = best_block
                            replaced = True
                            break
                    if not replaced:
                        final.append(best_block)
                    used_ids.add(id(best_block))

        # ── ★ 摘要页加权（方案1：修复中文财务指标题引用错误）──
        # 仅对财务指标类问题触发：把"主要会计数据"摘要页的 rerank 分数加一个小
        # 增量，让它在最终排序中顶到最前，LLM 就会引用摘要页而非详细报表页。
        # 指纹词是中文，英文年报块不含这些词 → 对 ERC 英文评测自动不触发。
        if is_financial_metric_query(query):
            boosted = []
            for p in final:
                if is_summary_page(p):
                    p["rerank_score"] = p.get("rerank_score", 0) + SUMMARY_BOOST
                    boosted.append(p.get("page_nums", []))
            if boosted:
                logger.info(
                    f"  [摘要页加权] 财务指标题，对 {len(boosted)} 个摘要页父块 "
                    f"+{SUMMARY_BOOST}：pages={boosted}"
                )

            # ── ★ 摘要页定向补捞（方案2：修复摘要页根本不在候选池的情况）──
            # 场景：详细报表的 rerank 分数远高于摘要页，摘要页被挤出 top-k，
            # 加权无从加起。此时从 backup_pool（完整 pre-rerank 父块池）中
            # 定向找出摘要页，强制塞入 final，替换分数最低的非保底块。
            # 只对中文财务指标题触发（英文块不含中文指纹词，自动跳过）。
            has_summary_in_final = any(is_summary_page(p) for p in final)
            if not has_summary_in_final and backup_pool:
                # 从全量池中找摘要页候选
                summary_candidates_pool = [
                    p for p in backup_pool
                    if is_summary_page(p) and id(p) not in set(id(x) for x in final)
                ]
                if summary_candidates_pool:
                    # 选 rerank 分数最高的摘要页（如果有的话），否则选 rrf 最高的
                    best_summary = max(
                        summary_candidates_pool,
                        key=lambda p: p.get("rerank_score", p.get("best_rrf_score", 0)),
                    )
                    # 给一个合理的虚拟分数（比现有最低分略高，排在末尾附近）
                    final.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
                    min_score = final[-1].get("rerank_score", 0) if final else 0
                    best_summary["rerank_score"] = min_score + 0.01

                    # 替换分数最低的非保底块
                    reserved_ids = set(id(p) for p in company_reserved)
                    replaced = False
                    for i in range(len(final) - 1, -1, -1):
                        if id(final[i]) not in reserved_ids:
                            logger.info(
                                f"  [摘要页补捞] 财务指标题但 top-k 无摘要页，"
                                f"从全量池补入 pages={best_summary.get('page_nums',[])} "
                                f"company={best_summary.get('company','')}, "
                                f"替换 score={final[i].get('rerank_score',0):.4f} 的块"
                            )
                            final[i] = best_summary
                            replaced = True
                            break
                    if not replaced:
                        final.append(best_summary)

        # 按 rerank_score 重新排序
        final.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        return final[:self.top_k]

    def _run_comparison_retrieval(self, per_company_queries: list[str],
                                   original_query: str,
                                   comparison_companies: list[str] = None,
                                   metric: str = "") -> list[dict]:
        """对比题专用检索（薄封装，核心逻辑见 comparison.comparison_retrieval）。

        每家公司独立检索 + 按公司过滤 + 指标关键词优先排序。
        """
        # 确保检索器已加载
        self._ensure_hybrid_retriever()

        return comparison_retrieval(
            hybrid_retriever=self._hybrid_retriever,
            run_hybrid_retrieval_fn=self._run_hybrid_retrieval,
            per_company_queries=per_company_queries,
            original_query=original_query,
            comparison_companies=comparison_companies or [],
            metric=metric,
        )

    # ══════════════════════════════════════════════
    # Phase 7：LLM 答案生成
    # ══════════════════════════════════════════════

    def ask(self, query: str, use_rewrite: bool = None) -> dict:
        """
        端到端问答：检索 + 生成带引用标注的答案（Phase 7 主入口）。

        这是面试演示时最常用的方法——一个问题进去，一个带来源的答案出来。

        参数:
            query: 用户自然语言问题
            use_rewrite: 是否启用 Query 改写（None 表示沿用实例默认设置）

        返回:
            dict {
                "query": str,             # 原始问题
                "answer": str,            # 带 [n] 引用标记的答案（或 "N/A"）
                "value": str,             # 纯答案（去引用标记，供评测对比）
                "references": list[dict], # 引用来源 [{pdf_sha1, page_index, company}]
                "cited_indices": list,    # 答案引用的上下文编号
                "parent_contexts": list,  # Rerank 后送入 LLM 的父块
                "search_result": dict,    # 完整的检索结果（含各步骤耗时）
                "gen_timing": float,      # LLM 生成耗时
                "total_time": float,      # 端到端总耗时
                "usage": dict,            # token 用量
            }
        """
        total_start = time.time()

        # 临时切换改写开关（不改变实例默认值）
        original_rewrite = self.use_rewrite
        if use_rewrite is not None:
            self.use_rewrite = use_rewrite

        try:
            # ── 前半段：完整检索管道（复用 search / search_simple）──
            if self.use_rewrite:
                search_result = self.search(query)
            else:
                search_result = self.search_simple(query)

            contexts = search_result["parent_contexts"]

            # ── 后半段：LLM 生成答案 ──
            gen = self._run_generation(query, contexts)
        finally:
            # 恢复原始改写开关，避免副作用
            self.use_rewrite = original_rewrite

        total_time = time.time() - total_start

        # ── 构建扁平化的耗时统计（面试展示用）──
        # 把嵌套在 search_result["timing"] 里的各步骤 + LLM 生成耗时
        # 汇总到一层，方便一眼看清瓶颈在哪
        search_timing = search_result.get("timing", {})
        timing_summary = {
            "query_rewrite": round(search_timing.get("rewrite", 0), 2),
            "retrieval": round(search_timing.get("retrieval", 0), 2),
            "expansion": round(search_timing.get("expansion", 0), 2),
            "rerank": round(search_timing.get("rerank", 0), 2),
            "llm_generation": round(gen["timing"], 2),
            "total": round(total_time, 2),
        }
        # 打印一行日志，方便跑批量评测时扫一眼
        logger.info(
            f"[RAGPipeline] 耗时: 改写={timing_summary['query_rewrite']}s "
            f"检索={timing_summary['retrieval']}s "
            f"扩展={timing_summary['expansion']}s "
            f"重排={timing_summary['rerank']}s "
            f"生成={timing_summary['llm_generation']}s "
            f"总计={timing_summary['total']}s"
        )

        return {
            "query": query,
            "answer": gen["answer"],
            "value": gen["value"],
            "references": gen["references"],
            "cited_indices": gen["cited_indices"],
            "parent_contexts": contexts,
            "search_result": search_result,
            "gen_timing": gen["timing"],
            "total_time": total_time,
            "usage": gen["usage"],
            "timing_summary": timing_summary,
        }

    def _run_generation(self, query: str, contexts: list[dict]) -> dict:
        """调用 LLM 生成器，基于父块上下文产出答案。

        延迟加载 QAGenerator（首次调用才建连，后续复用同一个客户端）。

        参数:
            query: 用户问题
            contexts: Rerank 后的父块列表

        返回:
            QAGenerator.generate() 的结果 dict
        """
        if self._qa_generator is None:
            from src.generator import QAGenerator
            self._qa_generator = QAGenerator(lang=self.lang)
            logger.debug("  QAGenerator 已加载")

        logger.info(f"[RAGPipeline] Step 5 LLM 生成（{len(contexts)} 个上下文）...")
        return self._qa_generator.generate(query, contexts)

    def generate(self, query: str, contexts: list[dict] = None) -> dict:
        """
        基于检索到的上下文调用 LLM 生成答案（兼容旧接口）。

        参数:
            query: 用户问题
            contexts: 父块上下文列表（可选，不传则自动执行完整检索管道）

        返回:
            QAGenerator.generate() 的结果 dict，含 answer / references 等
        """
        # 如果没有提供上下文，先执行检索
        if contexts is None:
            result = self.search(query)
            contexts = result["parent_contexts"]

        return self._run_generation(query, contexts)

    # ──────────────────────────────────────────────
    # 内部方法（Private Methods）
    # ──────────────────────────────────────────────

    def _run_query_rewriting(self, query: str, strategy: dict = None) -> tuple[list[str], Optional[str]]:
        """执行 Query 改写：根据路由策略选择性启用 HyDE / Multi-Query / 关键词扩展

        ★ 自适应策略路由（面试亮点）：
          不是所有问题都需要全部改写组件。路由器根据问题类型返回策略开关：
          - 人名题：跳过 HyDE（假设文档是散文体，与表格人名语义距离远）
          - 财务数字题：全量启用（HyDE 帮助匹配表格语义）
          - 复杂推理题：全量启用（多角度覆盖）
          这样既省 API 调用（人名题少 1 次 DeepSeek 请求），又避免噪声。

        参数:
            query: 用户原始问题
            strategy: 路由策略 dict（含 use_hyde/use_multi_query/use_query_expander 开关）
                      None 时走全量管道（向后兼容）

        返回:
            (queries, hyde_doc): tuple
                - queries: 改写后的所有查询列表（原始问题 + 改写版本，已去重）
                - hyde_doc: HyDE 生成的假设文档文本（或 None）
        """
        if not self.use_rewrite:
            logger.debug("  Query 改写已禁用，使用原始查询")
            return [query], None

        # 策略开关（None 时默认全部启用 = 向后兼容）
        if strategy is None:
            strategy = {"use_hyde": True, "use_multi_query": True, "use_query_expander": True}

        use_hyde = strategy.get("use_hyde", True)
        use_mq = strategy.get("use_multi_query", True)
        use_expander = strategy.get("use_query_expander", True)

        all_queries = [query]  # 原始问题始终保留
        hyde_doc = None

        # Multi-Query: 把问题从多个角度拆解（省 API 时可跳过）
        if use_mq:
            if self._multi_query is None:
                from src.query_rewriting.multi_query import MultiQueryRewriter
                self._multi_query = MultiQueryRewriter(num_queries=3, lang=self.lang)
                logger.debug("  MultiQueryRewriter 已加载")
            mq_queries = self._multi_query.rewrite(query)
            all_queries.extend(mq_queries)

        # HyDE: 生成假设的理想答案文档（人名题跳过，省 1 次 API 调用）
        if use_hyde:
            if self._hyde is None:
                from src.query_rewriting.hyde import HyDERewriter
                self._hyde = HyDERewriter(lang=self.lang)
                logger.debug("  HyDERewriter 已加载")
            hyde_doc = self._hyde.rewrite(query)
            if hyde_doc:
                all_queries.append(hyde_doc)

        # 关键词扩展（增强 BM25 匹配，纯正则/词表，零 API 开销）
        if use_expander:
            if self._query_expander is None:
                from src.query_rewriting.query_expander import QueryExpander
                self._query_expander = QueryExpander(lang=self.lang)
                logger.debug("  QueryExpander 已加载")
            expanded_query = self._query_expander.expand(query)
            all_queries.append(expanded_query)

        # 去重（保持顺序）
        seen = set()
        unique_queries = []
        for q in all_queries:
            if q not in seen:
                seen.add(q)
                unique_queries.append(q)

        return unique_queries, hyde_doc

    def _ensure_hybrid_retriever(self):
        """确保混合检索器已初始化（延迟加载）。

        从 _run_hybrid_retrieval 中提取出来的初始化逻辑，
        让 _run_comparison_retrieval 也能直接调用 hybrid_retriever.search()。
        """
        if self._hybrid_retriever is not None:
            return
        from src.retrieval.hybrid_retriever import HybridRetriever
        from src.retrieval.dense_retriever import DenseRetriever
        from src.retrieval.sparse_retriever import SparseRetriever

        if self._embedder is None:
            from src.embedding.embedder import Embedder
            self._embedder = Embedder()
            logger.debug("  Embedder (BGE-M3) 已加载（全局共享）")

        dense = DenseRetriever(embedder=self._embedder, index_dir=self.index_dir)
        sparse = SparseRetriever(index_dir=self.index_dir, lang=self.lang)
        self._hybrid_retriever = HybridRetriever(
            dense_retriever=dense, sparse_retriever=sparse, lang=self.lang
        )
        logger.debug("  HybridRetriever 已加载")

    def _run_hybrid_retrieval(self, queries: list[str]) -> list[dict]:
        """执行混合检索：稠密(FAISS) + 稀疏(BM25) + RRF 融合

        参数:
            queries: 查询列表（可能有多条改写后的查询）

        返回:
            混合检索结果（子块列表），按 RRF 分数降序
        """
        self._ensure_hybrid_retriever()

        if len(queries) > 1:
            # 多查询模式：分别检索后跨查询 RRF 融合
            return self._hybrid_retriever.search_multi_query(queries, top_k=HYBRID_TOP_K)
        else:
            # 单查询模式：直接混合检索
            return self._hybrid_retriever.search(queries[0], top_k=HYBRID_TOP_K)

    def _apply_company_boost(self, child_results: list[dict], query: str) -> list[dict]:
        """公司感知 RRF 加权：给问题中提到的公司的子块加分，防止被大公司淹没。

        原理：
          Multi-Query 改写会生成泛化子查询（丢失公司名），跨查询 RRF 融合时
          块多的大公司天然占优。这里在融合后、扩展前，给目标公司的块乘以系数，
          保证它在后续 rerank 候选池中有足够的代表。

        安全性（为什么不会误伤）：
          - 公司名提取失败（返回 None）→ 不加权，退化为原始行为
          - 公司不在索引中（如"贵州茅台"）→ 没有匹配的子块 → 不加权 → 防幻觉正常
          - 对比题走专门分支，不经过这里

        参数:
            child_results: 混合检索返回的子块列表（含 company 和 rrf_score 字段）
            query: 用户原始问题（用于提取公司名）

        返回:
            加权后重新排序的子块列表（原地修改 rrf_score，返回新排序）
        """
        if not child_results:
            return child_results

        # 1. 从问题中提取公司名（纯正则，不依赖词表）
        company = _extract_company_name(query)
        if not company:
            return child_results  # 提取失败，不做任何修改

        # 2. 检查该公司是否在检索结果中存在
        #    如果不存在（如 N/A 题问了不在库里的公司），不做加权
        has_company = any(r.get("company") == company for r in child_results)
        if not has_company:
            logger.debug(f"  [公司加权] '{company}' 不在检索结果中，跳过（可能是N/A题）")
            return child_results

        # 3. 给属于该公司的子块 RRF 分数乘以系数
        boosted_count = 0
        for r in child_results:
            if r.get("company") == company:
                r["rrf_score"] *= COMPANY_RRF_BOOST
                boosted_count += 1

        # 4. 重新按 rrf_score 降序排序（加权后顺序变了）
        child_results.sort(key=lambda x: x["rrf_score"], reverse=True)

        logger.info(
            f"  [公司加权] '{company}' ×{COMPANY_RRF_BOOST}，"
            f"加权 {boosted_count}/{len(child_results)} 个子块"
        )
        return child_results

    def _inject_metric_summary(self, parent_contexts: list[dict], query: str) -> list[dict]:
        """财务指标题 → 从全量索引定向注入摘要页。

        根因：
          年报的"主要会计数据和财务指标"摘要表（通常在前 10 页）是营业收入、
          净利润、总资产等核心指标的权威披露位置。但摘要表的文本格式（Markdown
          表格、密集数字）与问题的语义距离远于散文段落，导致 dense 和 BM25
          检索经常完全命中不了它。LLM 只能看到详细报表页，可能混淆易混指标
          （如"流动资产合计" vs "资产总计"）。

        修复：
          对财务指标题，从全量父块索引中按"公司 + 摘要页指纹"定向查找，
          注入候选池参与 rerank。与旧 Solution A 的关键区别：
          - 旧方案从已检索池中捞 → 池里根本没有 → 无米之炊
          - 新方案从全量索引中捞 → 一定能找到（如果存在的话）

        安全性（为什么不会误伤）：
          - 非财务指标题（人名题、是否题）→ is_financial_metric_query 返回 False → 不触发
          - N/A 题（公司不在索引中）→ 找不到摘要页 → 不注入 → 防幻觉正常
          - 对比题 → 走专门分支，不经过这里
          - 摘要页已在候选池中 → 跳过（去重）

        参数:
            parent_contexts: Small-to-Big 扩展后的父块列表
            query: 用户原始问题

        返回:
            可能追加了摘要页的父块列表
        """
        # 1. 只对财务指标题触发
        if not is_financial_metric_query(query):
            return parent_contexts

        # 2. 提取公司名
        company = _extract_company_name(query)
        if not company:
            return parent_contexts

        # 3. 确保 ContextExpander 已加载（它持有全量父块字典）
        if self._context_expander is None:
            from src.retrieval.context_expander import ContextExpander
            self._context_expander = ContextExpander(index_dir=self.index_dir)

        # 4. 从全量父块中查找该公司的摘要页
        #    条件：company 匹配 + is_summary_page（含"主要会计数据"+"财务指标"+页码<30）
        already_in_pool = {p.get("parent_id") for p in parent_contexts}
        injected = []
        for pid, pdata in self._context_expander.parents.items():
            if pdata.get("company") != company:
                continue
            if pid in already_in_pool:
                continue  # 已在候选池中，不重复注入
            if is_summary_page(pdata):
                # 构造与 context_expander.expand() 输出格式一致的 dict
                injected.append({
                    "parent_id": pid,
                    "text": pdata["text"],
                    "company": pdata["company"],
                    "file_sha1": pdata.get("file_sha1", ""),
                    "page_nums": pdata.get("page_nums", []),
                    "hit_children": [],       # 非检索命中，无子块信息
                    "best_rrf_score": 0.0,    # 无 RRF 分数，rerank 会重新打分
                    "num_hits": 0,
                })

        if injected:
            parent_contexts = parent_contexts + injected
            logger.info(
                f"  [摘要页注入] 财务指标题，从全量索引注入 {len(injected)} 个摘要页: "
                f"{[p.get('page_nums') for p in injected]}"
            )
        else:
            logger.debug(f"  [摘要页注入] '{company}' 无摘要页或已在池中，跳过")

        return parent_contexts

    def _run_context_expansion(self, child_results: list[dict]) -> list[dict]:
        """执行 Small-to-Big 上下文扩展

        将检索命中的子块映射到父块，返回完整段落作为 LLM 上下文。

        参数:
            child_results: 混合检索返回的子块列表

        返回:
            父块列表（已去重，按 best_rrf_score 降序）
        """
        if self._context_expander is None:
            from src.retrieval.context_expander import ContextExpander
            self._context_expander = ContextExpander(index_dir=self.index_dir)
            logger.debug("  ContextExpander 已加载")

        return self._context_expander.expand(child_results)

    # ──────────────────────────────────────────────
    # 辅助方法
    # ──────────────────────────────────────────────

    def reload_retriever(self):
        """重新加载检索器（用于索引更新后刷新）"""
        self._hybrid_retriever = None
        self._context_expander = None
        self._reranker = None
        logger.info("[RAGPipeline] 检索器已重置，下次调用将重新加载")

    def switch_index(self, index_dir, lang: str):
        """切换索引目录和语言（中英文知识库切换）。

        设计要点（为什么这样切才安全）：
        - Embedder（BGE-M3）和 Reranker（bge-reranker-v2-m3）本身是多语言模型，
          中英文都能用，**不需要重新加载**（加载一次要占好几 GB 显存，重加载又慢又危险）
        - 只有「检索器」（FAISS 索引 + BM25）和「答案生成器」（Prompt 语言）
          跟具体知识库绑定，切换时才需要重置
        - 重置后下次调用会用新的 index_dir / lang 延迟重建，达到切换效果

        参数:
            index_dir: 新的索引目录（中文=INDEX_DIR，英文=ERC_INDEX_DIR）
            lang: 语言，"zh" 或 "en"
        """
        # 如果索引和语言都没变，什么都不用做（避免无谓的重新加载）
        if index_dir == self.index_dir and lang == self.lang:
            return

        self.index_dir = index_dir
        self.lang = lang

        # 重置跟知识库绑定的组件，Embedder/Reranker 保留复用（多语言模型，无需重加载）：
        # - 检索器/扩展器：FAISS/BM25 索引和父子映射跟具体库绑定
        # - 生成器：Prompt 语言随 lang 变化
        # - 三个改写器：Prompt 语言也随 lang 变化（英文库绝不能用中文改写/假设文档）
        # - 路由器：分类规则语言随 lang 变化
        self._hybrid_retriever = None
        self._context_expander = None
        self._qa_generator = None
        self._hyde = None
        self._multi_query = None
        self._query_expander = None
        self._query_router = QueryRouter(lang=lang)  # ★ 重建路由器（切换分类规则语言）

        logger.info(f"[RAGPipeline] 已切换索引 → dir={index_dir}, lang={lang}")

    def get_status(self) -> dict:
        """获取管道各组件的加载状态"""
        return {
            "embedder": self._embedder is not None,
            "hybrid_retriever": self._hybrid_retriever is not None,
            "context_expander": self._context_expander is not None,
            "reranker": self._reranker is not None,
            "qa_generator": self._qa_generator is not None,
            "hyde": self._hyde is not None,
            "multi_query": self._multi_query is not None,
            "query_expander": self._query_expander is not None,
            "use_rewrite": self.use_rewrite,
            "top_k": self.top_k,
        }

    def format_parent_contexts(self, parent_contexts: list[dict]) -> str:
        """
        将父块上下文格式化为可读的文本，方便查看检索结果。

        参数:
            parent_contexts: 父块结果列表

        返回:
            格式化后的字符串
        """
        lines = []
        lines.append(f"{'='*60}")
        lines.append(f"检索上下文（共 {len(parent_contexts)} 个父块）")
        lines.append(f"{'='*60}")

        for i, p in enumerate(parent_contexts):
            lines.append(f"\n--- 父块 #{i+1} ---")
            lines.append(f"  公司: {p.get('company', 'N/A')}")
            lines.append(f"  页码: {p.get('page_nums', [])}")
            lines.append(f"  Rerank分数: {p.get('rerank_score', 'N/A')}")
            lines.append(f"  RRF分数: {p.get('best_rrf_score', 0):.4f}")
            lines.append(f"  命中子块数: {p.get('num_hits', 0)}")
            lines.append(f"  文本长度: {len(p.get('text', ''))} 字")
            lines.append(f"  内容预览: {p.get('text', '')[:200]}...")

        return "\n".join(lines)
