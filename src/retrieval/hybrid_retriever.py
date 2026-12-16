"""
混合检索器（Hybrid Retriever）
================================
将稠密检索（FAISS）和稀疏检索（BM25）的结果融合。

融合策略：RRF（Reciprocal Rank Fusion，倒数排名融合）

RRF 原理：
- 不直接用分数（因为 BM25 分数和 cosine 分数量纲完全不同，没法直接比较）
- 而是看"排名"：一条结果在两个检索器中分别排第几名
- RRF 公式: score(d) = Σ 1 / (k + rank_i(d))
  - k 是平滑常数（通常取 60），防止排名第一的权重过大
  - rank_i(d) 是文档 d 在第 i 个检索器中的排名
- 在两个检索器中都排名靠前的文档 → 最终分数最高

为什么用 RRF 而不是简单加权？
- 简单加权（如 0.7*dense + 0.3*sparse）需要调权重，而且分数量纲不同
- RRF 只看排名，对分数尺度不敏感，鲁棒性更好
- 学术界和工业界都广泛使用，效果好且不需要调参
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.config import HYBRID_TOP_K, DENSE_TOP_K, SPARSE_TOP_K
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever

# Keep native vector inference in the caller. BM25 can run while the dense
# encoder/FAISS releases the GIL. The pool is bounded across index reloads.
_SPARSE_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bm25")


class HybridRetriever:
    """混合检索器：稠密 + 稀疏 + RRF 融合"""

    def __init__(self, dense_retriever: DenseRetriever = None,
                 sparse_retriever: SparseRetriever = None,
                 index_dir=None, lang: str = "zh"):
        """
        初始化：加载两个检索器。

        参数:
            dense_retriever: 稠密检索器实例（可复用外部已创建的）
            sparse_retriever: 稀疏检索器实例
            index_dir: 索引目录（传给子检索器；默认 None 用中文索引）
            lang: 中文年报分词参数，支持 "zh"
        """
        if lang != "zh":
            raise ValueError("混合检索仅支持中文年报。")
        self.dense = dense_retriever or DenseRetriever(index_dir=index_dir)
        self.sparse = sparse_retriever or SparseRetriever(
            index_dir=index_dir,
            lang=lang,
            children_meta=self.dense.children_meta if dense_retriever is None else None,
        )
        self._company_rows = None
        print(f"[HybridRetriever] 混合检索器初始化完成（Dense + Sparse, lang={lang}）")

    def search(self, query: str, top_k: int = None,
               dense_top_k: int = None, sparse_top_k: int = None,
               rrf_k: int = 60, *, company: str | None = None,
               report_ids: frozenset[str] | None = None) -> list[dict]:
        """
        混合检索：分别用两个检索器搜索，然后用 RRF 融合。

        参数:
            query: 用户查询文本
            top_k: 最终返回前 K 条（默认 HYBRID_TOP_K=40）
            dense_top_k: 稠密检索各取多少条（默认 DENSE_TOP_K=30）
            sparse_top_k: 稀疏检索各取多少条（默认 SPARSE_TOP_K=30）
            rrf_k: RRF 平滑常数（默认 60，学术标准值）

        返回:
            融合后的结果列表，每条包含:
            {
                "child_id": ...,
                "parent_id": ...,
                "rrf_score": 0.032,     # RRF 融合分数
                "dense_rank": 3,         # 在稠密检索中的排名（None=未命中）
                "sparse_rank": 12,       # 在稀疏检索中的排名（None=未命中）
                "dense_score": 0.61,     # 原始 cosine 分数
                "sparse_score": 8.5,     # 原始 BM25 分数
                "company": ...,
                "file_sha1": ...,
                "page_nums": [...],
                "text": ...,
            }
        """
        top_k = top_k or HYBRID_TOP_K
        dense_top_k = dense_top_k or DENSE_TOP_K
        sparse_top_k = sparse_top_k or SPARSE_TOP_K

        # ── 第一步：分别检索 ──
        scope = {}
        if company is not None or report_ids is not None:
            if self._company_rows is None:
                positions = defaultdict(list)
                for index, child in enumerate(self.dense.children_meta):
                    positions[child["company"]].append(index)
                self._company_rows = {
                    name: np.array(indices, dtype=np.int64) for name, indices in positions.items()
                }
            rows = self._company_rows.get(company) if company is not None else range(len(self.dense.children_meta))
            if rows is None:
                return []
            if report_ids is not None:
                rows = np.array(
                    [i for i in rows if self.dense.children_meta[i]["file_sha1"] in report_ids],
                    dtype=np.int64,
                )
                if not len(rows):
                    return []
            scope["rows"] = rows
        sparse_future = _SPARSE_POOL.submit(
            self.sparse.search, query, top_k=sparse_top_k, **scope,
        )
        try:
            dense_results = self.dense.search(query, top_k=dense_top_k, **scope)
            sparse_results = sparse_future.result()
        finally:
            sparse_future.cancel()

        # ── 第二步：RRF 融合 ──
        # 用 child_id 作为唯一标识来合并结果
        merged = {}  # child_id → 合并后的结果

        for channel, candidates in (("dense", dense_results), ("sparse", sparse_results)):
            rank_key = f"{channel}_rank"
            score_key = f"{channel}_score"
            for result in candidates:
                cid = result["child_id"]
                if cid not in merged:
                    merged[cid] = {
                        "child_id": cid,
                        "parent_id": result["parent_id"],
                        "rrf_score": 0.0,
                        "dense_rank": None,
                        "sparse_rank": None,
                        "dense_score": None,
                        "sparse_score": None,
                        "company": result["company"],
                        "file_sha1": result["file_sha1"],
                        "page_nums": list(result["page_nums"]),
                        "text": result["text"],
                    }
                hit = merged[cid]
                if hit[rank_key] is None:
                    hit[rank_key] = result["rank"]
                    hit[score_key] = result["score"]
                    hit["rrf_score"] += 1.0 / (rrf_k + result["rank"])

        # ── 第三步：按 RRF 分数降序排列，取 Top-K ──
        sorted_results = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
        return sorted_results[:top_k]

    def search_multi_query(self, queries: list[str], top_k: int = None,
                           rrf_k: int = 60, *, company: str | None = None,
                           report_ids: frozenset[str] | None = None) -> list[dict]:
        """
        Multi-Query 检索：多条查询分别检索后合并去重。

        用于 Multi-Query 改写场景：
        1. 用户原始问题被拆成多个子问题
        2. 每个子问题分别做混合检索
        3. 所有结果按 RRF 再次融合去重

        参数:
            queries: 多条查询文本（包括原始问题 + 改写后的问题）
            top_k: 最终返回前 K 条
            rrf_k: RRF 平滑常数

        返回:
            融合去重后的结果列表
        """
        top_k = top_k or HYBRID_TOP_K

        # 相同查询只参与一次排名融合，避免重复计算和重复加权。
        merged = {}
        scope = {}
        if company is not None:
            scope["company"] = company
        if report_ids is not None:
            scope["report_ids"] = report_ids
        unique_queries = dict.fromkeys(query.strip() for query in queries if query.strip())
        for query in unique_queries:
            for rank, result in enumerate(self.search(query, top_k=top_k, **scope), start=1):
                child_id = result["child_id"]
                if child_id not in merged:
                    merged[child_id] = {**result, "rrf_score": 0.0}
                merged[child_id]["rrf_score"] += 1.0 / (rrf_k + rank)

        sorted_results = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
        return sorted_results[:top_k]
