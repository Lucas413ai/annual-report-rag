"""
稠密向量检索器（Dense Retriever）
================================
使用 FAISS 索引做语义相似度搜索。

原理：
- 把用户的查询文本用 BGE-M3 转成向量
- 在 FAISS 索引中找 cosine 相似度最高的 Top-K 个子块
- 返回子块的 ID、分数、元数据

为什么叫"稠密"？
- 向量是 1024 维的浮点数数组，每一维都有值 → "稠密"
- 对比 BM25 的"稀疏"表示（词袋模型，大部分维度是 0）
"""

import json
import os
import numpy as np
import faiss
from pathlib import Path
from typing import TYPE_CHECKING

from src.retrieval.index_metadata import chinese_index_metadata
from src.config import DENSE_TOP_K, EMBEDDING_MODEL_NAME, INDEX_DIR

if TYPE_CHECKING:
    from src.embedding.embedder import Embedder


class DenseRetriever:
    """FAISS 稠密向量检索器

    加载 Phase 4 构建的 FAISS 索引，对查询做语义搜索。
    """

    def __init__(self, embedder: "Embedder | None" = None, index_dir: Path = None):
        """
        初始化：加载 FAISS 索引 + 子块元数据。

        参数:
            embedder: Embedder 实例（如果外部已有就复用，避免重复加载模型）
            index_dir: 中文年报索引目录（默认 config.INDEX_DIR）
        """
        # 注意：外部可能传 str 或 Path，统一转成 Path 以支持 / 操作
        _index_dir = Path(index_dir) if index_dir else INDEX_DIR

        # 加载 FAISS 索引
        faiss_path = _index_dir / "faiss.index"
        if not faiss_path.exists():
            raise FileNotFoundError(
                f"FAISS 索引不存在: {faiss_path}\n请先运行: python run_indexing.py"
            )
        index_meta = chinese_index_metadata(_index_dir)
        # 检查索引与元数据后，再加载可能需要较多显存的模型。
        if os.name == "nt" and not str(faiss_path).isascii():
            # Windows 上 FAISS 的字符串路径接口无法稳定读取含 Unicode 的路径。
            self.index = faiss.deserialize_index(np.fromfile(faiss_path, dtype=np.uint8))
        else:
            self.index = faiss.read_index(str(faiss_path))
        meta_path = _index_dir / "children_meta.json"
        with meta_path.open(encoding="utf-8") as f:
            self.children_meta = json.load(f)
        if (
            not isinstance(self.children_meta, list)
            or len(self.children_meta) != self.index.ntotal
            or len({item["child_id"] for item in self.children_meta}) != self.index.ntotal
        ):
            raise ValueError(f"FAISS 向量与子块元数据不一致，请重建索引：{_index_dir}")

        expected_model = index_meta.get("embedding_model")
        actual_model = getattr(embedder, "model_path", EMBEDDING_MODEL_NAME)
        if expected_model and str(actual_model) != expected_model:
            raise ValueError(
                f"索引模型为 {expected_model!r}，当前模型为 {str(actual_model)!r}，"
                f"请使用相同模型或重建索引：{_index_dir}"
            )
        expected_dim = index_meta.get("embedding_dim")
        if expected_dim is not None and expected_dim != self.index.d:
            raise ValueError(f"FAISS 向量维度与索引元数据不一致，请重建索引：{_index_dir}")

        if embedder is None:
            from src.embedding.embedder import Embedder

            embedder = Embedder()
        self.embedder = embedder
        print(f"[DenseRetriever] FAISS 索引加载完成，共 {self.index.ntotal} 条向量 ({_index_dir.name})")

    def search(
        self, query: str, top_k: int = None, *, rows: np.ndarray | None = None,
    ) -> list[dict]:
        """
        对一条查询做稠密检索。

        参数:
            query: 用户查询文本
            top_k: 返回前 K 条结果（默认用 config 里的 DENSE_TOP_K=30）

        返回:
            结果列表，每条包含:
            {
                "child_id": "德明利_c00123",
                "parent_id": "德明利_p0012",
                "score": 0.65,          # cosine 相似度
                "rank": 1,              # 排名（从1开始）
                "company": "德明利",
                "file_sha1": "...",
                "page_nums": [51],
                "text": "子块原文...",
            }
        """
        available = self.index.ntotal if rows is None else len(rows)
        top_k = min(top_k or DENSE_TOP_K, available)
        if top_k <= 0 or not query.strip():
            return []

        # 1. 把查询文本转成向量
        query_vec = self.embedder.encode_single(query)
        # FAISS 要求 shape=(1, dim) 的 2D 数组
        query_vec = query_vec.reshape(1, -1).astype(np.float32)
        query_vec = np.ascontiguousarray(query_vec)
        if query_vec.shape[1] != self.index.d:
            raise ValueError(
                f"查询向量维度为 {query_vec.shape[1]}，索引维度为 {self.index.d}，"
                "请检查嵌入模型配置或重建索引"
            )

        # 2. 在 FAISS 中搜索 Top-K
        #    因为我们做了 L2 归一化，内积 = cosine 相似度
        #    分数越高越相似（范围大约 0~1）
        if rows is None:
            scores, indices = self.index.search(query_vec, top_k)
        else:
            selector = faiss.IDSelectorBatch(rows)
            scores, indices = self.index.search(
                query_vec, top_k, params=faiss.SearchParameters(sel=selector),
            )

        # 3. 组装结果
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0:  # FAISS 返回 -1 表示没有更多结果
                continue
            meta = self.children_meta[idx]
            results.append({
                "child_id": meta["child_id"],
                "parent_id": meta["parent_id"],
                "score": float(score),
                "rank": rank,
                "company": meta["company"],
                "file_sha1": meta["file_sha1"],
                "page_nums": list(meta["page_nums"]),
                "text": meta["text"],
            })

        return results

    def search_batch(self, queries: list[str], top_k: int = None) -> list[list[dict]]:
        """
        批量检索多条查询（Multi-Query 场景用）。

        参数:
            queries: 多条查询文本
            top_k: 每条查询返回前 K 条

        返回:
            二维列表，每条查询对应一组结果
        """
        return [self.search(q, top_k) for q in queries]
