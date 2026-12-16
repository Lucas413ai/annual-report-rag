"""稀疏与稠密检索共用的中文语料检查。"""
import json
from pathlib import Path


def chinese_index_metadata(directory: Path) -> dict:
    try:
        with (directory / "index_meta.json").open(encoding="utf-8") as stream:
            metadata = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError("缺少可读的语料标记，请运行 python run_indexing.py 重建中文年报索引。") from exc
    if not isinstance(metadata, dict) or metadata.get("corpus_language") != "zh":
        raise ValueError("索引未标明中文语料，请运行 python run_indexing.py 重建中文年报索引。")
    return metadata
