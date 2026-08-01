"""
切片模块 (Chunking)
====================
包含语义切片和父子块映射两个核心组件。

- SemanticChunker: 基于 BGE-M3 的语义边界检测，生成父块
- ParentChildBuilder: 将父块细分为子块，构建 Small-to-Big 映射
"""

from src.chunking.semantic_chunker import SemanticChunker, ParentChunk
from src.chunking.parent_child import ParentChildBuilder, ChildChunk

__all__ = [
    "SemanticChunker",
    "ParentChunk",
    "ParentChildBuilder",
    "ChildChunk",
]
