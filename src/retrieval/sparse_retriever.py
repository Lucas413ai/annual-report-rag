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
- 英文天然有空格分词，中文没有 → 用 jieba 分词
- 查询和文档必须用同样的分词方式，否则匹配不上
"""

import json
import pickle
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from pathlib import Path

from src.config import INDEX_DIR, SPARSE_TOP_K, BM25_K1, BM25_B


class SparseRetriever:
    """BM25 稀疏检索器

    加载 Phase 4 构建的 BM25 索引，对查询做关键词匹配搜索。
    支持中文（jieba 分词）和英文（空格分词 + 小写化）。
    """

    def __init__(self, index_dir: Path = None, lang: str = "zh"):
        """初始化：加载 BM25 索引 + 子块元数据

        参数:
            index_dir: 索引目录（默认 config.INDEX_DIR；ERC 英文评测传 ERC_INDEX_DIR）
            lang: 分词语言，"zh"=中文(jieba)，"en"=英文(空格+小写)
        """
        self.lang = lang

        # 确定索引目录（默认中文，ERC 评测时传入英文目录）
        # 注意：外部可能传 str 或 Path，统一转成 Path 以支持 / 操作
        _index_dir = Path(index_dir) if index_dir else INDEX_DIR

        # 加载 BM25 索引（pickle 序列化的对象）
        bm25_path = _index_dir / "bm25_corpus.pkl"
        if not bm25_path.exists():
            raise FileNotFoundError(
                f"BM25 索引不存在: {bm25_path}\n请先运行: python run_indexing.py"
            )

        with open(bm25_path, "rb") as f:
            bm25_data = pickle.load(f)

        self.bm25: BM25Okapi = bm25_data["bm25"]
        # tokenized_corpus 保存着，万一需要重建索引用
        self.tokenized_corpus = bm25_data["tokenized_corpus"]

        print(f"[SparseRetriever] BM25 索引加载完成，语料数: {len(self.tokenized_corpus)} ({_index_dir.name}, lang={lang})")

        # 加载子块元数据
        meta_path = _index_dir / "children_meta.json"
        with open(meta_path, "r", encoding="utf-8") as f:
            self.children_meta = json.load(f)

    def _tokenize(self, text: str) -> list[str]:
        """
        对文本做分词（必须和建索引时用同样的方式）。

        - 中文：jieba 分词，过滤单字符
        - 英文：空格分词 + 小写化 + 过滤短词和纯标点

        参数:
            text: 输入文本

        返回:
            分词列表
        """
        if self.lang == "en":
            # 英文分词：转小写 → 按非字母数字切分 → 过滤短词
            import re as _re
            tokens = _re.findall(r"[a-z0-9]+", text.lower())
            # 过滤长度 ≤1 的 token（单字母/单数字通常无意义）
            tokens = [t for t in tokens if len(t) > 1]
            return tokens
        else:
            # 中文分词（原有逻辑）
            tokens = jieba.lcut(text)
            # 过滤单字符（标点和无意义的字）
            tokens = [t for t in tokens if len(t) > 1]
            return tokens

    def search(self, query: str, top_k: int = None) -> list[dict]:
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

        # 2. 计算所有文档的 BM25 分数
        #    get_scores() 返回一个长度=语料数的数组，每个值是该文档的 BM25 分数
        all_scores = self.bm25.get_scores(query_tokens)

        # 3. 取 Top-K（用 argsort 排序，取分数最高的 K 个）
        #    argsort 是升序，所以 [::-1] 翻转为降序
        top_indices = np.argsort(all_scores)[::-1][:top_k]

        # 4. 组装结果
        results = []
        for rank, idx in enumerate(top_indices, start=1):
            score = float(all_scores[idx])
            if score <= 0:  # 分数为0说明没有任何词匹配，跳过
                break
            meta = self.children_meta[idx]
            results.append({
                "child_id": meta["child_id"],
                "parent_id": meta["parent_id"],
                "score": score,
                "rank": rank,
                "company": meta["company"],
                "file_sha1": meta["file_sha1"],
                "page_nums": meta["page_nums"],
                "text": meta["text"],
            })

        return results

    def search_batch(self, queries: list[str], top_k: int = None) -> list[list[dict]]:
        """批量检索多条查询"""
        return [self.search(q, top_k) for q in queries]
