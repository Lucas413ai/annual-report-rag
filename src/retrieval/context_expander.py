"""
Small-to-Big 上下文扩展器（Context Expander）
===============================================
将检索命中的子块扩展为父块，给 LLM 更完整的上下文。

核心思想：
- 检索时用子块（小、精确），命中率高
- 给 LLM 时用父块（大、完整），信息量足
- 这就是 "Small-to-Big"：小块检索，大块使用

流程：
1. 混合检索返回 Top-K 个子块
2. 通过 child_to_parent 映射，找到每个子块的父块
3. 用父块替换子块（多个子块可能属于同一个父块 → 去重）
4. 保留子块的命中信息（用于引用标注：知道是父块中的哪一段被命中了）

示例：
  命中子块: "2024年营业收入为5.2亿元"（child_id: 德明利_c00123）
  → 映射到父块: 包含完整的主营业务分析段落（parent_id: 德明利_p0012）
  → LLM 拿到完整段落，能给出更准确的回答
"""

import json
from pathlib import Path

from src.config import INDEX_DIR


class ContextExpander:
    """Small-to-Big 上下文扩展器

    将检索到的子块扩展为父块，为 LLM 提供完整上下文。
    """

    def __init__(self, index_dir: Path = None):
        """初始化：加载父块数据和子→父映射

        参数:
            index_dir: 中文年报索引目录（默认 config.INDEX_DIR）
        """
        # 注意：外部可能传 str 或 Path，统一转成 Path 以支持 / 操作
        _index_dir = Path(index_dir) if index_dir else INDEX_DIR

        # 加载所有父块（以 parent_id 为 key 的字典，方便查找）
        parents_path = _index_dir / "parents_all.json"
        if not parents_path.exists():
            raise FileNotFoundError(
                f"父块数据不存在: {parents_path}\n请先运行: python run_indexing.py"
            )
        with open(parents_path, "r", encoding="utf-8") as f:
            parents_list = json.load(f)

        # 转成字典 {parent_id: parent_data}，查找 O(1)
        self.parents = {p["parent_id"]: p for p in parents_list}
        if len(self.parents) != len(parents_list):
            raise ValueError(f"父块标识重复，请重建索引：{_index_dir}")

        # 加载子→父映射（其实子块元数据里已有 parent_id，这里做冗余备份）
        mapping_path = _index_dir / "child_to_parent.json"
        with open(mapping_path, "r", encoding="utf-8") as f:
            self.child_to_parent = json.load(f)

        print(f"[ContextExpander] 加载完成: {len(self.parents)} 父块, {len(self.child_to_parent)} 映射 ({_index_dir.name})")

    def expand(self, search_results: list[dict]) -> list[dict]:
        """
        将子块检索结果扩展为父块上下文。

        参数:
            search_results: 混合检索返回的子块结果列表

        返回:
            父块结果列表（已去重），每条包含:
            {
                "parent_id": "德明利_p0012",
                "text": "父块完整文本...",
                "company": "德明利",
                "file_sha1": "...",
                "page_nums": [51, 52],
                "hit_children": [           # 哪些子块命中了这个父块
                    {
                        "child_id": "德明利_c00123",
                        "text": "子块原文...",
                        "rrf_score": 0.032,
                        "dense_score": 0.65,
                        "sparse_score": 8.5,
                    },
                    ...
                ],
                "best_rrf_score": 0.032,    # 该父块下最高 RRF 分数
                "num_hits": 2,              # 命中子块数（越多说明越相关）
            }
        """
        # 按 parent_id 分组
        parent_groups = {}  # parent_id → {parent_data, hit_children: []}

        for result in search_results:
            child_id = result["child_id"]
            pid = result.get("parent_id") or self.child_to_parent.get(child_id)
            parent_data = self.parents.get(pid)
            if parent_data is None:
                continue
            child_sha1 = result.get("file_sha1")
            if result.get("company") and result["company"] != parent_data.get("company"):
                continue
            if child_sha1 and parent_data.get("file_sha1") != child_sha1:
                # 元数据不一致时丢弃证据，避免将内容和页码归给其他年报。
                continue

            if pid not in parent_groups:
                parent_groups[pid] = {
                    "parent_id": pid,
                    "text": parent_data["text"],
                    "company": parent_data["company"],
                    "file_sha1": parent_data["file_sha1"],
                    "page_nums": list(parent_data["page_nums"]),
                    "hit_children": [],
                    "best_rrf_score": 0.0,
                }

            # 记录命中的子块信息
            # ★ page_nums：子块来自哪一页（用于精准引用：跨页父块只引数据实际所在页）
            parent_groups[pid]["hit_children"].append({
                "child_id": child_id,
                "text": result["text"],
                "rrf_score": result.get("rrf_score", 0),
                "dense_score": result.get("dense_score"),
                "sparse_score": result.get("sparse_score"),
                "page_nums": list(result.get("page_nums") or []),
            })

            # 更新最高 RRF 分数
            rrf = result.get("rrf_score", 0)
            if rrf > parent_groups[pid]["best_rrf_score"]:
                parent_groups[pid]["best_rrf_score"] = rrf

        # 组装最终结果
        expanded = []
        for pid, group in parent_groups.items():
            group["num_hits"] = len(group["hit_children"])
            # 按 RRF 分数降序排列命中的子块
            group["hit_children"].sort(key=lambda x: x["rrf_score"], reverse=True)
            expanded.append(group)

        # 按 best_rrf_score 降序排列父块
        expanded.sort(key=lambda x: x["best_rrf_score"], reverse=True)

        return expanded
