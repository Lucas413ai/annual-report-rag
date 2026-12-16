"""中文年报检索管道。

search() 从问题解析来源，执行可选改写、混合检索、上下文扩展和证据排序。
search_simple() 复用同一流程，但关闭模型改写。ask() 在检索之后生成带引用的答案。
"""
import json
import time
import logging
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from threading import RLock
from typing import Optional

from src.config import DATA_DIR, HYBRID_TOP_K, INDEX_DIR, RERANK_TOP_N
from src.pipeline.comparison import comparison_evidence_complete, comparison_retrieval, comparison_rerank
from src.pipeline.scope import ReportScope, resolve_scope
from src.pipeline.table_evidence import SUMMARY_MAX_PAGE, TableEvidence
from src.query_rewriting.query_router import QueryRouter
from src.utils.helpers import compute_file_sha1
from src.utils.report_metadata import explicit_report_year

# 获取本模块的 logger
logger = logging.getLogger(__name__)


def _with_index_lock(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._index_lock:
            return method(self, *args, **kwargs)

    return locked


FINANCIAL_METRIC_TRIGGERS = [
    "营业收入", "营收", "净利润", "总资产", "净资产", "财务指标",
    "会计数据", "每股收益", "利润总额", "现金流", "营业总收入",
    "归属", "股东", "资产总额", "负债",
]

# 摘要页指纹：父块文本同时含这两个词才视为"主要会计数据"摘要节
SUMMARY_SIGNATURE_TERMS = ["主要会计数据", "财务指标"]

# 保留原基线的摘要加权常量。候选优先级还会结合实际指标行与会计期间。
SUMMARY_BOOST = 0.08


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
            index_dir: 中文年报索引目录，默认使用 config.INDEX_DIR
            lang: 中文年报检索参数，支持 "zh"
            thinking: 是否让答案生成器开启 DeepSeek 思考模式（默认 False）。
                      开启后 LLM 会先推理再作答，引用判断更精准，但成本更高、更慢。
                      透传给 QAGenerator。
        """
        if lang != "zh":
            raise ValueError("年报检索仅支持中文索引（lang='zh'）。")
        self.use_rewrite = use_rewrite
        self.top_k = top_k or RERANK_TOP_N
        self.index_dir = index_dir  # None = 默认中文索引
        self.lang = lang
        self.thinking = thinking
        self._index_lock = RLock()

        # 各组件初始为 None，第一次使用时才加载（延迟初始化）
        self._embedder = None
        self._hybrid_retriever = None
        self._context_expander = None
        self._reranker = None
        self._hyde = None
        self._multi_query = None
        self._query_expander = None
        self._qa_generator = None  # Phase 7: LLM 答案生成器
        self._comparison_decomposer = None
        self._index_metadata = None
        self._report_years = None
        self._table_evidence = None
        self._query_router = QueryRouter(lang=lang)  # ★ 自适应策略路由器（纯正则，零开销）

        logger.debug("初始化完成 (rewrite=%s, top_k=%s)", use_rewrite, self.top_k)

    # ──────────────────────────────────────────────
    # 对外接口（Public API）
    # ──────────────────────────────────────────────

    @_with_index_lock
    def search(self, query: str, *, use_rewrite: bool | None = None) -> dict:
        """
        完整检索管道：改写 → 检索 → 扩展。

        这是最常用的入口，会调用 DeepSeek API 做 Query 改写，
        然后执行混合检索（稠密+BM25+RRF），最后做 Small-to-Big 扩展。

        参数:
            query: 用户自然语言问题
            use_rewrite: 单次请求的改写选项，None 沿用实例配置。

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
        total_start = time.perf_counter()
        timing = {}

        logger.info("[RAGPipeline] 开始检索，问题长度 %d", len(query))

        # ── Step 0: 识别可拆解的中文对比题 ──
        decomp = self._decompose_comparison(query)
        scope = self._scope(query)
        # When different report years belong to individual companies, a single
        # shared comparison filter would drop valid evidence for one of them.
        is_comparison = decomp["is_comparison"] and not scope.company_years
        comparison_companies = decomp["companies"] if is_comparison else []
        report_ids = self._reports_for_year(decomp["report_year"] if is_comparison else scope.report_year)
        if scope.unavailable or (report_ids is not None and not report_ids):
            return self._empty_search(query, total_start, scope.companies, comparison_companies)
        multiple = not is_comparison and len(scope.companies) > 1

        # ── Step 1: Query 改写（根据策略选择性启用）──
        rewrite_start = time.perf_counter()
        if multiple:
            queries, hyde_doc = [query], None
        elif is_comparison:
            # 各公司使用一条本地拆解的查询，跳过生成式改写。
            queries = decomp["per_company_queries"]
            hyde_doc = None
            logger.info(f"  Step 1 对比题拆解: {len(queries)} 条子查询（跳过LLM改写）")
        else:
            queries, hyde_doc = self._run_query_rewriting(
                query, strategy=self._query_router.route(query), use_rewrite=use_rewrite
            )
            logger.info(f"  Step 1 改写完成: {len(queries)} 条查询 ({time.perf_counter()-rewrite_start:.1f}s)")
        timing["rewrite"] = time.perf_counter() - rewrite_start

        # ── Step 2: 混合检索 + RRF ──
        search_start = time.perf_counter()
        if is_comparison:
            # 两个检索器分别在各公司的子块范围内取候选。
            child_results = self._run_comparison_retrieval(
                decomp["per_company_queries"],
                comparison_companies=comparison_companies,
                metric=decomp["metric"],
                report_ids=report_ids,
            )
        else:
            child_results = self._scoped_retrieval(queries, scope)
        timing["retrieval"] = time.perf_counter() - search_start
        logger.info(f"  Step 2 检索完成: {len(child_results)} 子块 ({timing['retrieval']:.1f}s)")

        # ── Step 3: Small-to-Big 上下文扩展 ──
        expand_start = time.perf_counter()
        parent_contexts = self._run_context_expansion(child_results)
        timing["expansion"] = time.perf_counter() - expand_start
        logger.info(f"  Step 3 扩展完成: {len(parent_contexts)} 父块 ({timing['expansion']:.2f}s)")

        # Keep the old comparison branch independent of the single-report table route.
        rerank_start = time.perf_counter()
        if is_comparison:
            for company in comparison_companies:
                parent_contexts = self._inject_metric_summary(
                    parent_contexts, decomp["metric"], company=company, report_ids=report_ids,
                )
            parent_contexts = self._run_comparison_rerank(
                parent_contexts, query, companies=comparison_companies, metric=decomp["metric"],
            )
        elif multiple:
            # These questions may ask about nonfinancial topics, e.g. risk
            # disclosures. Balance sources but do not force an accounting summary.
            parent_contexts = self._run_comparison_rerank(
                parent_contexts, query, companies=list(scope.companies)
            )
        else:
            parent_contexts = self._rank_single(parent_contexts, query, scope)
        timing["rerank"] = time.perf_counter() - rerank_start
        logger.info(f"  Step 4 重排完成: {len(parent_contexts)} 父块 ({timing['rerank']:.2f}s)")

        timing["total"] = time.perf_counter() - total_start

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
            "comparison_report_ids": sorted(report_ids) if is_comparison and report_ids is not None else None,
            "scope_companies": list(scope.companies),
        }

    @_with_index_lock
    def search_simple(self, query: str, *, split_comparison: bool = True) -> dict:
        """
        简化检索管道（不调用 API，跳过 Query 改写）。

        适合快速测试或不需要改写的简单问题。

        参数:
            query: 用户自然语言问题
            split_comparison: 默认启用来源约束与本地拆解。仅供离线评测时关闭，复现全库整句检索。

        返回:
            与 search() 相同的 dict 结构
        """
        if split_comparison:
            return self.search(query, use_rewrite=False)

        total_start = time.perf_counter()
        timing = {}

        logger.info("[RAGPipeline] 整句检索，问题长度 %d", len(query))

        # 跳过改写，直接用原始 query
        timing["rewrite"] = 0

        # 混合检索
        search_start = time.perf_counter()
        child_results = self._run_hybrid_retrieval([query])
        timing["retrieval"] = time.perf_counter() - search_start

        # Small-to-Big 扩展
        expand_start = time.perf_counter()
        parent_contexts = self._run_context_expansion(child_results)
        timing["expansion"] = time.perf_counter() - expand_start

        # Rerank 重排序
        rerank_start = time.perf_counter()
        parent_contexts = self._run_rerank(parent_contexts, query)
        timing["rerank"] = time.perf_counter() - rerank_start

        timing["total"] = time.perf_counter() - total_start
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

    def _get_index_metadata(self) -> dict:
        if self._index_metadata is None:
            meta_path = Path(self.index_dir or INDEX_DIR) / "index_meta.json"
            if meta_path.is_file():
                with meta_path.open(encoding="utf-8") as stream:
                    self._index_metadata = json.load(stream)
            else:
                self._index_metadata = {}
        return self._index_metadata

    def _decompose_comparison(self, query: str) -> dict:
        return self._get_decomposer().detect(query, self._get_index_metadata().get("companies", ()))

    def _scope(self, query: str) -> ReportScope:
        return resolve_scope(query, self._get_index_metadata().get("companies", ()))

    @staticmethod
    def _empty_search(query, started, scope_companies, companies):
        elapsed = time.perf_counter() - started
        return {
            "query": query, "queries_used": [], "hyde_doc": None, "child_results": [],
            "parent_contexts": [], "total_time": elapsed,
            "timing": {"rewrite": 0, "retrieval": 0, "expansion": 0, "rerank": 0, "total": elapsed},
            "is_comparison": bool(companies), "comparison_companies": companies,
            "comparison_report_ids": [] if companies else None, "scope_companies": list(scope_companies),
            "reason": "source_unavailable",
        }

    def _scoped_retrieval(self, queries: list[str], scope: ReportScope) -> list[dict]:
        if scope.unavailable:
            return []
        if not scope.companies:
            if not scope.report_year:
                return self._run_hybrid_retrieval(queries)
            return self._run_hybrid_retrieval(queries, report_ids=self._reports_for_year(scope.report_year))
        results = []
        for company in scope.companies:
            ids = self._reports_for_year(scope.year_for(company))
            if ids is not None and not ids:
                continue
            hits = self._run_hybrid_retrieval(queries, company=company, report_ids=ids)
            quota = max(1, HYBRID_TOP_K // len(scope.companies))
            results.extend(hits[:quota])
        return results

    @_with_index_lock
    def evidence_in_scope(self, query: str, references: list[dict]) -> bool:
        """Check the original question even if a model rewrote its tool calls."""
        return self._check_references(self._citation_scope(query), references)

    def _citation_scope(self, query):
        """Capture immutable file sets before releasing the index for generation."""
        scope = self._scope(query)
        allowed = {
            company: self._reports_for_year(scope.year_for(company))
            for company in scope.companies or ("",)
        }
        return scope, allowed

    @staticmethod
    def _check_references(citation_scope, references):
        scope, allowed = citation_scope
        if scope.unavailable or (scope.report_year and not references):
            return False
        covered = set()
        for ref in references:
            company = ref.get("company")
            if scope.companies and company not in scope.companies:
                return False
            ids = allowed[company if scope.companies else ""]
            if ids is not None and ref.get("pdf_sha1") not in ids:
                return False
            covered.add(company)
        return covered.issuperset(scope.companies)

    def _rank_single(self, contexts, query, scope):
        if len(scope.companies) != 1 or self._context_expander is None:
            return self._run_rerank(contexts, query)
        if self._table_evidence is None:
            self._table_evidence = TableEvidence(self._context_expander.parents)
        preferred = self._table_evidence.select(
            query, scope.companies[0], self._reports_for_year(scope.report_year)
        )
        if not preferred:
            return self._run_rerank(contexts, query)

        # Reuse expanded blocks and their original child page provenance whenever
        # possible. Keep a single slot for the strongest matching annual table.
        pool = {block["parent_id"]: block for block in contexts}
        for pid, block in preferred:
            if pid not in pool:
                pool[pid] = {
                    "parent_id": pid, "text": block["text"], "company": block["company"],
                    "file_sha1": block["file_sha1"], "page_nums": list(block["page_nums"]),
                    "hit_children": [], "best_rrf_score": 0.0, "num_hits": 0,
                }
        ranked = self._run_rerank(list(pool.values()), query)
        first_id = preferred[0][0]
        first = next((p for p in ranked if p["parent_id"] == first_id), pool[first_id])
        return [first, *(p for p in ranked if p["parent_id"] != first_id)][:self.top_k]

    def _reports_for_year(self, year: str) -> frozenset[str] | None:
        if not year:
            return None
        if self._report_years is None:
            info = self._get_index_metadata()
            recorded = info.get("report_years")
            if recorded is None:
                # Older indexes have report hashes but no period manifest. Only trust filenames
                # whose corresponding PDF bytes match a hash that was indexed.
                known = set(info.get("report_sha1s", ()))
                recorded = {}
                if known:
                    for pdf in DATA_DIR.glob("*"):
                        if pdf.suffix.lower() != ".pdf":
                            continue
                        report_year = explicit_report_year(pdf.name)
                        if not report_year:
                            continue
                        try:
                            digest = compute_file_sha1(pdf)
                        except OSError:
                            continue
                        if digest in known:
                            recorded[digest] = report_year
            self._report_years = recorded
        return frozenset(digest for digest, value in self._report_years.items() if value == year)

    @_with_index_lock
    def comparison_companies(self, query: str) -> list[str]:
        """Resolve companies when the configured comparison syntax is unambiguous."""
        comparison = self._decompose_comparison(query)
        return comparison["companies"] if comparison["is_comparison"] else []

    @_with_index_lock
    def comparison_report_ids(self, query: str) -> frozenset[str] | None:
        """Resolve report hashes when a comparison explicitly names the report year."""
        if self._scope(query).company_years:
            return None
        return self._reports_for_year(self._decompose_comparison(query)["report_year"])

    def _run_comparison_rerank(self, parent_contexts: list[dict], query: str,
                                companies: list[str], metric: str = "") -> list[dict]:
        """对比题专用 Rerank（薄封装，核心逻辑见 comparison.comparison_rerank）。

        单批评分后按公司和证据页组织候选。
        """
        if not parent_contexts:
            return []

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
            summary_ids={block["parent_id"] for block in parent_contexts if metric and is_summary_page(block)},
        )

    def _run_rerank(self, parent_contexts: list[dict], query: str) -> list[dict]:
        """Rank a single pool and retain the original two front-matter slots."""
        if not parent_contexts:
            return []

        # 延迟加载 Reranker 模型
        if self._reranker is None:
            from src.reranker import CrossEncoderReranker
            self._reranker = CrossEncoderReranker()
            logger.debug("  CrossEncoderReranker 已加载")

        ranked = self._reranker.rerank(query, parent_contexts, top_n=self.top_k + 4)
        front = [p for p in ranked if min(p.get("page_nums") or [999]) < 20][:2]
        reserved = {p["parent_id"] for p in front}
        final = front + [p for p in ranked if p["parent_id"] not in reserved][:max(0, self.top_k - len(front))]

        # ── ★ 摘要页加权（方案1：修复中文财务指标题引用错误）──
        # 仅对财务指标类问题触发：把"主要会计数据"摘要页的 rerank 分数加一个小
        # 增量，让它在最终排序中顶到最前，LLM 就会引用摘要页而非详细报表页。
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

        # 按 rerank_score 重新排序
        final.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        return final[:self.top_k]

    def _run_comparison_retrieval(self, per_company_queries: list[str],
                                   comparison_companies: list[str],
                                   metric: str = "", report_ids: frozenset[str] | None = None) -> list[dict]:
        """对比题专用检索（薄封装，核心逻辑见 comparison.comparison_retrieval）。

        每家公司独立检索 + 按公司过滤 + 指标关键词优先排序。
        """
        # 确保检索器已加载
        self._ensure_hybrid_retriever()

        return comparison_retrieval(
            hybrid_retriever=self._hybrid_retriever,
            per_company_queries=per_company_queries,
            comparison_companies=comparison_companies,
            metric=metric,
            report_ids=report_ids,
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
        total_start = time.perf_counter()

        rewrite_enabled = self.use_rewrite if use_rewrite is None else use_rewrite
        with self._index_lock:
            search_result = (
                self.search(query, use_rewrite=True)
                if rewrite_enabled
                else self.search_simple(query)
            )
            contexts = search_result["parent_contexts"]
            generator = self._get_qa_generator()
            citation_scope = self._citation_scope(query)

        # 已捕获与当前证据同一语言的生成器，可在索引锁之外生成答案。
        companies = search_result.get("comparison_companies", [])
        gen = (
            generator.generate(query, contexts, comparison_companies=companies)
            if companies else generator.generate(query, contexts)
        )
        incomplete = gen.get("status") != "error" and not comparison_evidence_complete(
            companies, gen["references"], search_result.get("comparison_report_ids"),
        )
        reason = "incomplete_comparison_evidence"
        if gen.get("status") != "error" and not incomplete:
            incomplete = not self._check_references(citation_scope, gen["references"])
            reason = "citation_out_of_scope"
        if incomplete:
            gen = {**gen, "answer": "N/A", "value": "N/A", "references": [], "cited_indices": []}

        total_time = time.perf_counter() - total_start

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
            "status": "insufficient_evidence" if incomplete else gen.get("status"),
            "reason": reason if incomplete else gen.get("reason", ""),
            "references": gen["references"],
            "cited_indices": gen["cited_indices"],
            "parent_contexts": contexts,
            "search_result": search_result,
            "gen_timing": gen["timing"],
            "total_time": total_time,
            "usage": gen["usage"],
            "timing_summary": timing_summary,
        }

    def _get_qa_generator(self):
        """获取当前索引对应的生成器。调用方负责持有索引锁。"""
        if self._qa_generator is None:
            from src.generator import QAGenerator

            self._qa_generator = QAGenerator(lang=self.lang, thinking=self.thinking)
            logger.debug("  QAGenerator 已加载")
        return self._qa_generator

    def generate(self, query: str, contexts: list[dict] = None) -> dict:
        """
        基于检索到的上下文调用 LLM 生成答案（兼容旧接口）。

        参数:
            query: 用户问题
            contexts: 父块上下文列表（可选，不传则自动执行完整检索管道）

        返回:
            QAGenerator.generate() 的结果 dict，含 answer / references 等
        """
        with self._index_lock:
            if contexts is None:
                contexts = self.search(query)["parent_contexts"]
            generator = self._get_qa_generator()

        return generator.generate(query, contexts)

    # ──────────────────────────────────────────────
    # 内部方法（Private Methods）
    # ──────────────────────────────────────────────

    def _run_query_rewriting(
        self,
        query: str,
        strategy: dict = None,
        use_rewrite: bool | None = None,
    ) -> tuple[list[str], Optional[str]]:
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
        enabled = self.use_rewrite if use_rewrite is None else use_rewrite
        if not enabled:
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

        dense = DenseRetriever(embedder=self._embedder, index_dir=self.index_dir)
        self._embedder = dense.embedder
        sparse = SparseRetriever(
            index_dir=self.index_dir, lang=self.lang, children_meta=dense.children_meta
        )
        self._hybrid_retriever = HybridRetriever(
            dense_retriever=dense, sparse_retriever=sparse, lang=self.lang
        )
        logger.debug("  HybridRetriever 已加载")

    def _run_hybrid_retrieval(self, queries: list[str], **scope) -> list[dict]:
        """执行混合检索：稠密(FAISS) + 稀疏(BM25) + RRF 融合

        参数:
            queries: 查询列表（可能有多条改写后的查询）

        返回:
            混合检索结果（子块列表），按 RRF 分数降序
        """
        self._ensure_hybrid_retriever()

        if len(queries) > 1:
            # 多查询模式：分别检索后跨查询 RRF 融合
            return self._hybrid_retriever.search_multi_query(queries, top_k=HYBRID_TOP_K, **scope)
        else:
            # 单查询模式：直接混合检索
            return self._hybrid_retriever.search(queries[0], top_k=HYBRID_TOP_K, **scope)

    def _inject_metric_summary(
        self, parent_contexts: list[dict], query: str, *, company: str | None = None,
        report_ids: frozenset[str] | None = None,
    ) -> list[dict]:
        """For comparisons, add front-page candidates within the same source filters."""
        if not company or not is_financial_metric_query(query):
            return parent_contexts

        # 确保 ContextExpander 已加载（它持有全量父块字典）
        if self._context_expander is None:
            from src.retrieval.context_expander import ContextExpander
            self._context_expander = ContextExpander(index_dir=self.index_dir)

        # 从全量父块中查找该公司的摘要页
        #    条件：company 匹配 + is_summary_page（含"主要会计数据"+"财务指标"+页码<30）
        already_in_pool = {p.get("parent_id") for p in parent_contexts}
        injected = []
        for pid, pdata in self._context_expander.parents.items():
            if pdata.get("company") != company:
                continue
            if report_ids is not None and pdata.get("file_sha1") not in report_ids:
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
                    "page_nums": list(pdata.get("page_nums") or []),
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
            logger.debug("  [摘要页注入] 无新增候选")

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

    @_with_index_lock
    def reload_retriever(self):
        """索引更新后刷新检索器与父块映射。"""
        self._hybrid_retriever = None
        self._context_expander = None
        self._index_metadata = None
        self._report_years = None
        self._table_evidence = None
        logger.info("[RAGPipeline] 检索器已重置，下次调用将重新加载")

    @contextmanager
    def use_index(self, index_dir, lang: str = "zh"):
        """在同一语料库内运行多个操作，退出后保留已选索引以复用缓存。"""
        with self._index_lock:
            self.switch_index(index_dir, lang)
            yield self

    @_with_index_lock
    def switch_index(self, index_dir, lang: str = "zh"):
        """切换到另一份中文索引，保留模型和改写器缓存。"""
        if lang != "zh":
            raise ValueError("年报检索仅支持中文索引（lang='zh'）。")
        if index_dir == self.index_dir:
            return

        self.index_dir = index_dir
        self.reload_retriever()
        logger.info("[RAGPipeline] 已切换中文索引目录：%s", index_dir)

    @_with_index_lock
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
