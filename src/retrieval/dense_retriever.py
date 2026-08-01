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
import numpy as np
import faiss
from pathlib import Path

from src.config import INDEX_DIR, DENSE_TOP_K
from src.embedding.embedder import Embedder


class DenseRetriever:
    """FAISS 稠密向量检索器

    加载 Phase 4 构建的 FAISS 索引，对查询做语义搜索。
    """

    def __init__(self, embedder: Embedder = None, index_dir: Path = None):
        """
        初始化：加载 FAISS 索引 + 子块元数据。

        参数:
            embedder: Embedder 实例（如果外部已有就复用，避免重复加载模型）
            index_dir: 索引目录（默认 config.INDEX_DIR；ERC 英文评测传 ERC_INDEX_DIR）
        """
        # 加载 Embedder（如果没传入就自己创建）
        self.embedder = embedder or Embedder()

        # 确定索引目录（默认中文，ERC 评测时传入英文目录）
        # 注意：外部可能传 str 或 Path，统一转成 Path 以支持 / 操作
        _index_dir = Path(index_dir) if index_dir else INDEX_DIR

        # 加载 FAISS 索引
        faiss_path = _index_dir / "faiss.index"
        if not faiss_path.exists():
            raise FileNotFoundError(
                f"FAISS 索引不存在: {faiss_path}\n请先运行: python run_indexing.py"
            )
        self.index = faiss.read_index(str(faiss_path))
        print(f"[DenseRetriever] FAISS 索引加载完成，共 {self.index.ntotal} 条向量 ({_index_dir.name})")

        # 加载子块元数据（用于返回来源信息）
        meta_path = _index_dir / "children_meta.json"
        with open(meta_path, "r", encoding="utf-8") as f:
            self.children_meta = json.load(f)

    def search(self, query: str, top_k: int = None) -> list[dict]:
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
        top_k = top_k or DENSE_TOP_K

        # 1. 把查询文本转成向量
        query_vec = self.embedder.encode_single(query)
        # FAISS 要求 shape=(1, dim) 的 2D 数组
        query_vec = query_vec.reshape(1, -1).astype(np.float32)
        query_vec = np.ascontiguousarray(query_vec)

        # 2. 在 FAISS 中搜索 Top-K
        #    因为我们做了 L2 归一化，内积 = cosine 相似度
        #    分数越高越相似（范围大约 0~1）
        scores, indices = self.index.search(query_vec, top_k)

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
                "page_nums": meta["page_nums"],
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
