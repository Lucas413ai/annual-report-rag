"""
对比题专用检索与重排（Comparison Retrieval & Rerank）
====================================================
处理"哪家公司 X 更高：A, B, C"这类多公司对比问题。

核心问题：
- 对比题用整句检索时，文档短/关键词密集的小公司会霸占 Top-K，
  大公司（如 MITSUI 200+ 页年报）的数据被淹没 → LLM 看不到就没法比较。

解法：
- 检索阶段：每家公司独立检索（大搜索深度），按公司过滤 + 指标关键词优先
- 重排阶段：每家公司独立精排，均匀分配槽位 + 强制选入包含指标数据的块

这两个函数由 rag_pipeline.py 在检测到对比题时调用。
"""

import logging

from src.pipeline.metric_utils import (
    build_metric_keywords,
    build_metric_nospace,
    build_metric_core_words,
    metric_hits,
    child_matches_company,
    matches_company,
    has_metric_data,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# 对比题检索常量
# ──────────────────────────────────────────────
PER_COMPANY_QUOTA = 15      # 每家公司最终保留的子块数
COMPANY_MATCH_MIN = 8       # 每家公司至少匹配本公司块数
SEARCH_TOP_K = 150          # 每家公司独立检索的搜索深度
DENSE_TOP_K_CMP = 100       # 对比题稠密检索 Top-K
SPARSE_TOP_K_CMP = 100      # 对比题稀疏检索 Top-K


def comparison_retrieval(
    hybrid_retriever,
    run_hybrid_retrieval_fn,
    per_company_queries: list[str],
    original_query: str,
    comparison_companies: list[str],
    metric: str = "",
) -> list[dict]:
    """
    对比题专用检索：每家公司独立检索 + 按公司过滤 + 指标关键词优先。

    三层保障：
    1. 每家公司独立检索（大搜索深度 Top-150），避免小公司霸占槽位
    2. 优先取 company 字段匹配该公司的块
    3. 在匹配块中，优先选包含指标关键词的块（如 "total assets"）

    参数:
        hybrid_retriever: HybridRetriever 实例（已初始化）
        run_hybrid_retrieval_fn: 管道的 _run_hybrid_retrieval 方法引用
        per_company_queries: 按公司拆解的子查询列表
        original_query: 用户原始问题
        comparison_companies: 公司名列表（与 per_company_queries 一一对应）
        metric: 对比指标（如 "total assets"、"shareholders' equity"）

    返回:
        合并去重后的子块列表，按 RRF 分数降序
    """
    merged = {}  # child_id → result

    # 构建指标关键词（用于优先排序）
    metric_keywords = build_metric_keywords(metric)

    def _metric_relevance(r: dict) -> int:
        """计算一个块与指标的相关度（关键词命中数）"""
        return metric_hits(r, metric_keywords)

    # 1. 每家公司独立检索 + 公司过滤 + 指标优先排序
    for i, q in enumerate(per_company_queries):
        company = (comparison_companies[i]
                   if comparison_companies and i < len(comparison_companies)
                   else f"公司{i+1}")

        results = hybrid_retriever.search(
            q, top_k=SEARCH_TOP_K,
            dense_top_k=DENSE_TOP_K_CMP,
            sparse_top_k=SPARSE_TOP_K_CMP,
        )

        # 分成两组：属于该公司的 / 其他的
        matched = [r for r in results if child_matches_company(r, company)]
        others = [r for r in results if not child_matches_company(r, company)]

        # 在公司匹配块中，按指标关键词命中数降序排序
        # 命中数相同时按 RRF 分数降序（保留原始排名作为 tiebreaker）
        matched.sort(key=lambda r: (_metric_relevance(r), r["rrf_score"]),
                     reverse=True)

        company_pick = matched[:COMPANY_MATCH_MIN]
        remaining_quota = PER_COMPANY_QUOTA - len(company_pick)
        fill_pick = others[:max(remaining_quota, 0)]

        selected = company_pick + fill_pick
        added = 0
        for r in selected:
            cid = r["child_id"]
            if cid not in merged:
                merged[cid] = r
                added += 1
            elif r["rrf_score"] > merged[cid]["rrf_score"]:
                merged[cid] = r

        logger.debug(
            f"    [分司检索] {company}: 搜{len(results)}条, "
            f"匹配本公司 {len(matched)} 条(取{len(company_pick)}), "
            f"补充 {len(fill_pick)} 条, 新增 {added} 条"
        )
        if company_pick:
            top = company_pick[0]
            logger.debug(f"      最佳匹配: company={top.get('company','')}, "
                  f"pages={top.get('page_nums',[])}, "
                  f"指标命中={_metric_relevance(top)}, "
                  f"text={top.get('text','')[:100]}")

    # 2. 原始整句查询也检索一次（补充整体语义相关的块）
    orig_results = run_hybrid_retrieval_fn([original_query])
    orig_added = 0
    for r in orig_results:
        cid = r["child_id"]
        if cid not in merged:
            merged[cid] = r
            orig_added += 1
        elif r["rrf_score"] > merged[cid]["rrf_score"]:
            merged[cid] = r
    logger.info(f"    [分司检索] 整句补充: {len(orig_results)} 条, 新增 {orig_added} 条")

    # 3. 按 RRF 分数降序排列
    result_list = sorted(merged.values(),
                         key=lambda x: x["rrf_score"], reverse=True)
    logger.info(f"    [分司检索] 合并去重后共 {len(result_list)} 条子块")

    return result_list


def comparison_rerank(
    reranker,
    parent_contexts: list[dict],
    query: str,
    companies: list[str],
    metric: str = "",
    top_k: int = 8,
) -> list[dict]:
    """
    对比题专用 Rerank：按公司分别精排 + 指标数据强制选入。

    核心问题：Cross-Encoder 系统性给表格页低分（因为 PyMuPDF 把表格文字
    粘成 "Totalassets" "Researchanddev"），导致选出来的全是散文页。

    解法：每家公司选 3 个块：
    - 槽位 A：rerank 分数最高的（语义最相关）
    - 槽位 B：rerank 分数次高的（补充上下文）
    - 槽位 C：包含指标数据的（用去空格匹配处理粘连文本）

    参数:
        reranker: CrossEncoderReranker 实例（已初始化）
        parent_contexts: Small-to-Big 扩展后的全部父块
        query: 用户原始问题
        companies: 参与对比的公司名列表
        metric: 对比指标（如 "total assets"）
        top_k: 最终保留的总块数

    返回:
        精选后的父块列表（每家公司最多 3 块，不再全局排序截断）
    """
    # 构建指标匹配模式
    metric_nospace = build_metric_nospace(metric)
    metric_core_words = build_metric_core_words(metric)

    def _has_metric_data(block: dict) -> bool:
        return has_metric_data(block, metric_nospace, metric_core_words)

    # 按公司分组
    company_groups = {comp: [] for comp in companies}
    unmatched = []
    for p in parent_contexts:
        p_company = p.get("company", "")
        placed = False
        for comp in companies:
            if comp.lower() in p_company.lower():
                company_groups[comp].append(p)
                placed = True
                break
        if not placed:
            unmatched.append(p)

    # 均匀分配槽位
    n_companies = len(companies)
    # 每家 3 个槽位（rerank top-2 + 指标数据 1），总数不超过 top_k
    slots_per_company = max(top_k // n_companies, 3)
    remainder = top_k - slots_per_company * n_companies

    final = []
    for comp in companies:
        group = company_groups[comp]
        if not group:
            logger.debug(f"  [分司rerank] {comp}: 0 个候选块（检索阶段漏了）")
            continue
        # 独立 rerank
        n_take = min(len(group), slots_per_company + 4)
        ranked = reranker.rerank(query, group, top_n=n_take)

        picked = []
        picked_ids = set()

        # 槽位 A+B：rerank 分数最高的 2 个
        for p in ranked:
            if len(picked) >= 2:
                break
            picked.append(p)
            picked_ids.add(id(p))

        # 槽位 C：包含指标数据的块（从 rerank 候选中找，不限排名）
        metric_block = None
        for p in ranked:
            if id(p) not in picked_ids and _has_metric_data(p):
                metric_block = p
                break
        # rerank 候选中没找到，从整个公司组中找
        if metric_block is None:
            for p in group:
                if id(p) not in picked_ids and _has_metric_data(p):
                    p["rerank_score"] = p.get("best_rrf_score", 0)
                    metric_block = p
                    break

        if metric_block is not None:
            picked.append(metric_block)
            picked_ids.add(id(metric_block))

        final.extend(picked)
        has_data = "✓有数据" if metric_block else "✗无数据块"
        logger.debug(
            f"  [分司rerank] {comp}: {len(group)}个候选 → "
            f"取{len(picked)}个 {has_data}, "
            f"pages={[p.get('page_nums',[]) for p in picked]}"
        )

    # 未归属的块补剩余名额
    if unmatched and remainder > 0:
        ranked_unmatched = reranker.rerank(query, unmatched, top_n=remainder)
        final.extend(ranked_unmatched[:remainder])

    # ★ 不再按全局 rerank_score 排序截断！
    # 指标数据块（如财务表格）rerank 分数通常很低，但它是关键证据。
    # 每家公司已通过 slots_per_company 控制了数量，不需要再全局截断。
    return final
