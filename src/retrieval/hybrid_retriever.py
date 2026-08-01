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

from src.config import HYBRID_TOP_K, DENSE_TOP_K, SPARSE_TOP_K
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever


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
            lang: 分词语言，"zh"=中文，"en"=英文（传给 SparseRetriever）
        """
        self.dense = dense_retriever or DenseRetriever(index_dir=index_dir)
        self.sparse = sparse_retriever or SparseRetriever(index_dir=index_dir, lang=lang)
        print(f"[HybridRetriever] 混合检索器初始化完成（Dense + Sparse, lang={lang}）")

    def search(self, query: str, top_k: int = None,
               dense_top_k: int = None, sparse_top_k: int = None,
               rrf_k: int = 60) -> list[dict]:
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
        dense_results = self.dense.search(query, top_k=dense_top_k)
        sparse_results = self.sparse.search(query, top_k=sparse_top_k)

        # ── 第二步：RRF 融合 ──
        # 用 child_id 作为唯一标识来合并结果
        merged = {}  # child_id → 合并后的结果

        # 处理稠密检索结果
        for r in dense_results:
            cid = r["child_id"]
            if cid not in merged:
                merged[cid] = {
                    "child_id": cid,
                    "parent_id": r["parent_id"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None,
                    "company": r["company"],
                    "file_sha1": r["file_sha1"],
                    "page_nums": r["page_nums"],
                    "text": r["text"],
                }
            merged[cid]["dense_rank"] = r["rank"]
            merged[cid]["dense_score"] = r["score"]
            # RRF: 1 / (k + rank)
            merged[cid]["rrf_score"] += 1.0 / (rrf_k + r["rank"])

        # 处理稀疏检索结果
        for r in sparse_results:
            cid = r["child_id"]
            if cid not in merged:
                merged[cid] = {
                    "child_id": cid,
                    "parent_id": r["parent_id"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None,
                    "company": r["company"],
                    "file_sha1": r["file_sha1"],
                    "page_nums": r["page_nums"],
                    "text": r["text"],
                }
            merged[cid]["sparse_rank"] = r["rank"]
            merged[cid]["sparse_score"] = r["score"]
            merged[cid]["rrf_score"] += 1.0 / (rrf_k + r["rank"])

        # ── 第三步：按 RRF 分数降序排列，取 Top-K ──
        sorted_results = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
        return sorted_results[:top_k]

    def search_multi_query(self, queries: list[str], top_k: int = None,
                           rrf_k: int = 60) -> list[dict]:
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

        # 每条查询分别做混合检索
        all_results = []
        for q in queries:
            results = self.search(q, top_k=top_k)
            all_results.append(results)

        # 跨查询 RRF 融合
        merged = {}
        for query_results in all_results:
            # 用 enumerate 直接拿到排名（0-based），避免 query_results.index(r) 的 O(n²) 查找
            for rank_0, r in enumerate(query_results):
                cid = r["child_id"]
                if cid not in merged:
                    merged[cid] = {
                        "child_id": cid,
                        "parent_id": r["parent_id"],
                        "rrf_score": 0.0,
                        "dense_rank": r.get("dense_rank"),
                        "sparse_rank": r.get("sparse_rank"),
                        "dense_score": r.get("dense_score"),
                        "sparse_score": r.get("sparse_score"),
                        "company": r["company"],
                        "file_sha1": r["file_sha1"],
                        "page_nums": r["page_nums"],
                        "text": r["text"],
                    }
                # rank_0 是 0-based，RRF 用 1-based 排名
                merged[cid]["rrf_score"] += 1.0 / (rrf_k + rank_0 + 1)

        sorted_results = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
        return sorted_results[:top_k]
