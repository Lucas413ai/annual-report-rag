"""
检索模块（Retrieval）
=====================
包含稠密检索、稀疏检索、混合检索、上下文扩展。

使用方式：
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.context_expander import ContextExpander

    retriever = HybridRetriever()
    results = retriever.search("德明利2024年营收")

    expander = ContextExpander()
    parent_contexts = expander.expand(results)
"""

from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.context_expander import ContextExpander
