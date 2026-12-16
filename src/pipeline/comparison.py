"""Retrieve and rank separate sources for each company in a comparison."""

from collections import deque

from src.pipeline.metric_utils import (
    build_metric_core_words, build_metric_keywords, build_metric_nospace,
    has_metric_data, metric_hits,
)


PER_COMPANY_QUOTA = 15
SEARCH_TOP_K = 100


def comparison_evidence_complete(companies: list[str], references: list[dict],
                                 report_ids: frozenset[str] | None = None) -> bool:
    """Require a page per company and keep every citation within the named report year."""
    if report_ids is not None and any(ref.get("pdf_sha1") not in report_ids for ref in references):
        return False
    covered = {
        reference.get("company")
        for reference in references
        if type(reference.get("page_index")) is int and reference["page_index"] >= 0
    }
    return covered.issuperset(companies)


def comparison_retrieval(
    hybrid_retriever, per_company_queries: list[str],
    comparison_companies: list[str], metric: str = "", report_ids: frozenset[str] | None = None,
) -> list[dict]:
    keywords = build_metric_keywords(metric)
    candidates = []
    for company, query in zip(comparison_companies, per_company_queries, strict=True):
        hits = hybrid_retriever.search(
            query, top_k=SEARCH_TOP_K, dense_top_k=SEARCH_TOP_K,
            sparse_top_k=SEARCH_TOP_K, company=company, report_ids=report_ids,
        )
        hits.sort(key=lambda hit: (metric_hits(hit, keywords), hit["rrf_score"]), reverse=True)
        candidates.extend(hits[:PER_COMPANY_QUOTA])
    return candidates


def comparison_rerank(
    reranker, parent_contexts: list[dict], query: str, companies: list[str],
    metric: str = "", top_k: int = 8, summary_ids: set[str] | None = None,
) -> list[dict]:
    """Score in one batch, then interleave distinct pages from each company."""
    if not parent_contexts or top_k <= 0:
        return []

    by_company = {company: [] for company in companies}
    for block in reranker.rerank(query, parent_contexts, top_n=len(parent_contexts)):
        if block.get("company") in by_company:
            by_company[block["company"]].append(block)

    compact_metric = build_metric_nospace(metric)
    metric_words = build_metric_core_words(metric)
    summary_ids = summary_ids or set()

    def evidence_priority(block):
        return has_metric_data(block, compact_metric, metric_words), block.get("parent_id") in summary_ids

    queues = deque()
    for group in by_company.values():
        group.sort(key=evidence_priority, reverse=True)
        covered_pages = set()
        distinct, duplicate = [], []
        for block in group:
            source_pages = {(block.get("file_sha1"), page) for page in block.get("page_nums", ())}
            if source_pages and source_pages <= covered_pages:
                duplicate.append(block)
            else:
                distinct.append(block)
                covered_pages.update(source_pages)
        if group:
            queues.append(deque(distinct + duplicate))

    result = []
    while queues and len(result) < top_k:
        candidates = queues.popleft()
        result.append(candidates.popleft())
        if candidates:
            queues.append(candidates)
    return result
