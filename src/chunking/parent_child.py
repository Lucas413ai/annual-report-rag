"""
父子块持久化模块
================
职责：把 SemanticChunker 产出的父块和子块保存为 JSON 文件。

v3 变化：切片逻辑已移入 semantic_chunker.py（双层语义切分），
本模块只负责序列化和统计。

输出文件（存到 CHUNKS_DIR）：
- {document_id}_children.json  : 所有子块（Phase 4 做 embedding 的输入）
- {document_id}_parents.json   : 所有父块（检索时做上下文扩展）
- {document_id}_mapping.json   : child_id → parent_id 映射表
- {document_id}_stats.json     : 统计信息
"""

import json
import re
from dataclasses import asdict
from pathlib import Path

from src.config import CHUNKS_DIR
from src.utils.helpers import get_logger, ensure_dir
from src.chunking.semantic_chunker import ParentChunk, ChildChunk

logger = get_logger("chunking")


class ParentChildBuilder:
    """
    保存父子块数据到 JSON 文件。

    用法:
        builder = ParentChildBuilder()
        stats = builder.save(child_chunks, parent_chunks, "狮头股份")
    """

    def save(
        self,
        child_chunks: list[ChildChunk],
        parent_chunks: list[ParentChunk],
        company: str,
        output_dir: Path = CHUNKS_DIR,
        *,
        document_id: str | None = None,
    ) -> dict:
        """
        保存切片结果到 JSON 文件。document_id 为缓存文件名的标识。
        旧有调用可以省略 document_id，文件名沿用公司名称。

        返回:
            统计信息字典
        """
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", document_id or company).strip(" .")
        if not stem:
            raise ValueError("切片文件标识不能为空")
        ensure_dir(output_dir)

        # ── 子块文件 ──
        children_path = output_dir / f"{stem}_children.json"
        children_data = [asdict(c) for c in child_chunks]
        with open(children_path, "w", encoding="utf-8") as f:
            json.dump(children_data, f, ensure_ascii=False)

        # ── 父块文件 ──
        parents_path = output_dir / f"{stem}_parents.json"
        parents_data = []
        for p in parent_chunks:
            d = asdict(p)
            d["sentence_range"] = list(d["sentence_range"])  # tuple → list
            parents_data.append(d)
        with open(parents_path, "w", encoding="utf-8") as f:
            json.dump(parents_data, f, ensure_ascii=False)

        # ── 映射表 ──
        mapping_path = output_dir / f"{stem}_mapping.json"
        mapping = {c.child_id: c.parent_id for c in child_chunks}
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False)

        # ── 统计信息 ──
        child_lengths = [len(c.text) for c in child_chunks]
        parent_lengths = [len(p.text) for p in parent_chunks]

        stats = {
            "company": company,
            "num_parents": len(parent_chunks),
            "num_children": len(child_chunks),
            "avg_parent_len": round(sum(parent_lengths) / max(len(parent_lengths), 1), 1),
            "avg_child_len": round(sum(child_lengths) / max(len(child_lengths), 1), 1),
            "min_child_len": min(child_lengths) if child_lengths else 0,
            "max_child_len": max(child_lengths) if child_lengths else 0,
            "avg_children_per_parent": round(
                len(child_chunks) / max(len(parent_chunks), 1), 2
            ),
        }

        stats_path = output_dir / f"{stem}_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        logger.info(
            f"{company}: 已保存 → "
            f"{len(child_chunks)} 子块, {len(parent_chunks)} 父块"
        )

        return stats
