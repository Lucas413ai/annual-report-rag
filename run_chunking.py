"""
Phase 3 运行脚本：语义切片 + Small-to-Big 父子块
==================================================
读取 data/processed/*.json（Phase 2 的输出），
执行语义切片 → 父子块构建 → 保存到 data/processed/chunks/

用法:
    python run_chunking.py                  # 处理全部 11 份年报
    python run_chunking.py 狮头股份          # 只处理指定公司
    python run_chunking.py --threshold 0.45 # 调整语义阈值
"""

import sys
import json
import time
from pathlib import Path

# 把项目根目录加入 sys.path，这样可以直接 from src.xxx import ...
sys.path.insert(0, str(Path(__file__).parent))

from src.config import PROCESSED_DIR, CHUNKS_DIR, SEMANTIC_BREAK_THRESHOLD
from src.chunking.semantic_chunker import SemanticChunker
from src.chunking.parent_child import ParentChildBuilder
from src.utils.helpers import get_logger, truncate_text

logger = get_logger("run_chunking")


def load_processed_json(json_path: Path) -> dict:
    """
    读取 Phase 2 生成的 JSON 文件。

    JSON 结构:
    {
        "file_name": "狮头股份：2025年年度报告.pdf",
        "file_sha1": "c37ac91f...",
        "company": "狮头股份",
        "total_pages": 207,
        "pages": [{"page_num": 0, "text": "...", "tables": []}, ...]
    }
    """
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def process_one_company(
    chunker: SemanticChunker,
    builder: ParentChildBuilder,
    json_path: Path,
    break_threshold: float,
) -> dict | None:
    """
    处理一份年报：语义切片 → 父子块 → 保存。

    返回统计信息，失败返回 None。
    """
    company = json_path.stem  # 文件名去掉 .json 就是公司名
    logger.info(f"{'='*50}")
    logger.info(f"开始处理: {company}")
    logger.info(f"{'='*50}")

    # 读取 Phase 2 的输出
    try:
        doc = load_processed_json(json_path)
    except Exception as e:
        logger.error(f"{company}: 读取 JSON 失败 → {e}")
        return None

    pages = doc.get("pages", [])
    file_sha1 = doc.get("file_sha1", "")
    company_name = doc.get("company", company)

    if not pages:
        logger.warning(f"{company}: 没有页面数据，跳过")
        return None

    logger.info(f"{company}: {len(pages)} 页, SHA1={file_sha1[:12]}...")

    # ── 双层语义切片 → 父块 + 子块（v3 一次产出）──
    start_time = time.time()
    parent_chunks, child_chunks = chunker.chunk_document(
        pages=pages,
        company=company_name,
        file_sha1=file_sha1,
        parent_threshold=break_threshold,
    )
    chunk_time = time.time() - start_time

    if not parent_chunks:
        logger.warning(f"{company}: 切片结果为空，跳过")
        return None

    # ── 保存结果 ──
    stats = builder.save(
        child_chunks=child_chunks,
        parent_chunks=parent_chunks,
        company=company_name,
    )

    stats["chunk_time_seconds"] = round(chunk_time, 1)

    # 打印摘要
    logger.info(f"{company} 完成 ✓")
    logger.info(f"  父块: {stats['num_parents']} 个, 平均 {stats['avg_parent_len']} 字符")
    logger.info(f"  子块: {stats['num_children']} 个, 平均 {stats['avg_child_len']} 字符")
    logger.info(f"  每个父块平均 {stats['avg_children_per_parent']} 个子块")
    logger.info(f"  切片耗时: {chunk_time:.1f}s")

    # 打印前 3 个子块示例（帮助直观感受切片质量）
    logger.info(f"  ── 子块示例 ──")
    for c in child_chunks[:3]:
        logger.info(f"  [{c.child_id}] {truncate_text(c.text, 80)}")

    return stats


def main():
    """主入口：遍历所有 JSON 文件并执行切片"""

    # 解析命令行参数
    target_company = None
    break_threshold = SEMANTIC_BREAK_THRESHOLD

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--threshold" and i + 1 < len(args):
            break_threshold = float(args[i + 1])
            i += 2
        elif not args[i].startswith("--"):
            target_company = args[i]
            i += 1
        else:
            i += 1

    # 找到所有待处理的 JSON 文件
    json_files = sorted(PROCESSED_DIR.glob("*.json"))

    if target_company:
        json_files = [f for f in json_files if f.stem == target_company]
        if not json_files:
            logger.error(f"找不到公司 '{target_company}' 的 JSON 文件")
            logger.info(f"可用的公司: {[f.stem for f in sorted(PROCESSED_DIR.glob('*.json'))]}")
            sys.exit(1)

    logger.info(f"待处理: {len(json_files)} 份年报")
    logger.info(f"语义阈值: {break_threshold}")
    logger.info(f"输出目录: {CHUNKS_DIR}")

    # ── 初始化模型（只加载一次，所有公司共用）──
    logger.info("初始化 SemanticChunker（加载 BGE-M3 模型）...")
    chunker = SemanticChunker()
    builder = ParentChildBuilder()

    # ── 逐份处理 ──
    all_stats = []
    total_start = time.time()

    for json_path in json_files:
        stats = process_one_company(
            chunker=chunker,
            builder=builder,
            json_path=json_path,
            break_threshold=break_threshold,
        )
        if stats:
            all_stats.append(stats)

    total_time = time.time() - total_start

    # ── 汇总报告 ──
    logger.info(f"\n{'='*60}")
    logger.info(f"全部完成！共处理 {len(all_stats)} 份年报")
    logger.info(f"总耗时: {total_time:.1f}s")
    logger.info(f"{'='*60}")

    total_parents = sum(s["num_parents"] for s in all_stats)
    total_children = sum(s["num_children"] for s in all_stats)
    logger.info(f"总计: {total_parents} 个父块, {total_children} 个子块")

    # 保存汇总统计
    summary_path = CHUNKS_DIR / "_summary.json"
    summary = {
        "total_companies": len(all_stats),
        "total_parents": total_parents,
        "total_children": total_children,
        "break_threshold": break_threshold,
        "total_time_seconds": round(total_time, 1),
        "per_company": all_stats,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"汇总统计已保存: {summary_path}")


if __name__ == "__main__":
    main()
