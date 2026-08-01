"""
RAG 管道模块
=============
端到端 RAG 流程编排。

使用方式：
    from src.pipeline.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline(use_rewrite=True)
    result = pipeline.search("德明利2024年营业收入是多少")
"""

from src.pipeline.rag_pipeline import RAGPipeline
