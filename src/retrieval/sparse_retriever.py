"""
BM25 稀疏检索器（Sparse Retriever）
====================================
使用 BM25 算法做关键词匹配检索。

原理：
- BM25 是经典的"词袋"检索算法，看查询中的词在文档中出现了多少次
- 出现次数越多、该词越稀有 → 分数越高
- 擅长精确关键词匹配（如"应收账款"、"研发投入"等财务术语）

为什么需要它？
- 稠密检索（向量）擅长语义理解，但可能漏掉精确关键词
- BM25 擅长关键词精确匹配，但不理解语义
- 两者互补 → 混合检索效果更好

中文分词：
- 中文财务指标采用 jieba 分词
- 查询和文档必须用同样的分词方式，否则匹配不上
"""

import json
import pickle
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from pathlib import Path

from src.retrieval.index_metadata import chinese_index_metadata
from src.config import INDEX_DIR, SPARSE_TOP_K


class SparseRetriever:
    """BM25 稀疏检索器

    加载 Phase 4 构建的 BM25 索引，对查询做关键词匹配搜索。
    使用与建库一致的结巴分词。
    """

    def __init__(
        self, index_dir: Path = None, lang: str = "zh", *, children_meta=None
    ):
        """初始化：加载 BM25 索引 + 子块元数据

        参数:
            index_dir: 索引目录（默认 config.INDEX_DIR）
            lang: 中文年报分词参数，支持 "zh"
            children_meta: 同一索引的子块元数据，可与稠密检索器复用。
        """
        if lang != "zh":
            raise ValueError("中文年报分词仅支持 lang='zh'。")

        # 注意：外部可能传 str 或 Path，统一转成 Path 以支持 / 操作
        _index_dir = Path(index_dir) if index_dir else INDEX_DIR

        # 加载 BM25 索引（pickle 序列化的对象）
        bm25_path = _index_dir / "bm25_corpus.pkl"
        if not bm25_path.exists():
            raise FileNotFoundError(
                f"BM25 索引不存在: {bm25_path}\n请先运行: python run_indexing.py"
            )

        chinese_index_metadata(_index_dir)
        with open(bm25_path, "rb") as f:
            bm25_data = pickle.load(f)

        self.bm25: BM25Okapi = bm25_data["bm25"]
        # tokenized_corpus 保存着，万一需要重建索引用
        self.tokenized_corpus = bm25_data["tokenized_corpus"]

        if children_meta is None:
            with (_index_dir / "children_meta.json").open(encoding="utf-8") as f:
                children_meta = json.load(f)
        if (
            not isinstance(children_meta, list)
            or len(children_meta) != self.bm25.corpus_size
            or len(self.tokenized_corpus) != self.bm25.corpus_size
        ):
            raise ValueError(f"BM25 语料与子块元数据不一致，请重建索引：{_index_dir}")
        self.children_meta = children_meta
        print(f"[SparseRetriever] BM25 索引加载完成，语料数: {len(self.tokenized_corpus)} ({_index_dir.name}, lang={lang})")

    def _tokenize(self, text: str) -> list[str]:
        """与索引构建一致，过滤单字符词项。"""
        return [token for token in jieba.lcut(text) if len(token) > 1]

    def search(
        self, query: str, top_k: int = None, *, rows: np.ndarray | None = None,
    ) -> list[dict]:
        """
        对一条查询做 BM25 检索。

        参数:
            query: 用户查询文本
            top_k: 返回前 K 条结果（默认用 config 里的 SPARSE_TOP_K=30）

        返回:
            结果列表，格式与 DenseRetriever 一致:
            {child_id, parent_id, score, rank, company, file_sha1, page_nums, text}
        """
        top_k = top_k or SPARSE_TOP_K

        # 1. 对查询分词
        query_tokens = self._tokenize(query)
        if not query_tokens or top_k <= 0:
            return []

        # 2. 计算所有文档的 BM25 分数
        #    get_scores() 返回一个长度=语料数的数组，每个值是该文档的 BM25 分数
        all_scores = (
            self.bm25.get_scores(query_tokens) if rows is None
            else self.bm25.get_batch_scores(query_tokens, rows.tolist())
        )

        # 3. 取 Top-K（用 argsort 排序，取分数最高的 K 个）
        #    argsort 是升序，所以 [::-1] 翻转为降序
        top_indices = np.argsort(all_scores)[::-1][:top_k]

        # 4. 组装结果
        results = []
        for rank, index in enumerate(top_indices, start=1):
            score = float(all_scores[index])
            if score <= 0:  # 分数为0说明没有任何词匹配，跳过
                break
            idx = index if rows is None else rows[index]
            meta = self.children_meta[idx]
            results.append({
                "child_id": meta["child_id"],
                "parent_id": meta["parent_id"],
                "score": score,
                "rank": rank,
                "company": meta["company"],
                "file_sha1": meta["file_sha1"],
                "page_nums": list(meta["page_nums"]),
                "text": meta["text"],
            })

        return results

    def search_batch(self, queries: list[str], top_k: int = None) -> list[list[dict]]:
        """批量检索多条查询"""
        return [self.search(q, top_k) for q in queries]
