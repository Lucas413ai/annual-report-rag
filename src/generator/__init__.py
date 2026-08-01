"""
generator 包 —— LLM 答案生成模块（Phase 7）

对外导出：
    QAGenerator: 基于 DeepSeek 的 RAG 答案生成器
"""

from src.generator.qa_generator import QAGenerator

__all__ = ["QAGenerator"]
