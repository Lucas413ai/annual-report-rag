"""
Phase 4 运行脚本：向量化 + 索引构建
=====================================
读取 data/processed/chunks/ 下的子块数据，执行：
1. BGE-M3 向量化 → FAISS 索引（稠密检索）
2. jieba 分词 → BM25 索引（稀疏检索）
3. 合并所有公司的父块 + 映射表 → index/ 目录

产出文件（index/ 目录）：
  - faiss.index         : FAISS 向量索引文件
  - children_meta.json  : 子块元数据（ID、公司、页码等，用于检索后定位来源）
  - parents_all.json    : 全部父块（Small-to-Big 上下文扩展用）
  - child_to_parent.json: 子块ID → 父块ID 的映射
  - bm25_corpus.pkl     : BM25 分词后的语料（检索时加载用）
  - index_meta.json     : 索引统计信息

用法:
    python run_indexing.py              # 全量构建
    python run_indexing.py --verify     # 只验证已有索引
"""

import sys
import json
import time
import pickle
from pathlib import Path

import numpy as np
import jieba
import faiss
from rank_bm25 import BM25Okapi
from tqdm import tqdm

# 把项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import CHUNKS_DIR, DATA_DIR, INDEX_DIR, BM25_K1, BM25_B
from src.embedding.embedder import Embedder
from src.pdf_loader.admission import chinese_report_files
from src.utils.helpers import get_logger
from src.utils.report_metadata import explicit_report_year

logger = get_logger("run_indexing")


# ============================================================
# 第一步：加载所有公司的子块数据
# ============================================================
def active_reports() -> dict[str, str]:
    """Identify the source filenames by content hash after PDF admission checks."""
    return chinese_report_files(DATA_DIR)


def load_all_chunks(active: dict[str, str] | None = None) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Read child chunks, parent chunks and their mappings for the current reports."""
    if active is None:
        active = active_reports()
    children_files = sorted(CHUNKS_DIR.glob("*_children.json"))
    selected = {}
    for path in children_files:
        with path.open(encoding="utf-8") as stream:
            children = json.load(stream)
        digests = {child.get("file_sha1") for child in children}
        if len(digests) != 1:
            continue
        digest = next(iter(digests))
        if digest in active and (digest not in selected or path.stem == f"{digest}_children"):
            selected[digest] = path, children

    missing = [name for digest, name in active.items() if digest not in selected]
    if missing:
        raise ValueError(f"请先运行 python run_chunking.py。缺少当前版本的切片：{'、'.join(missing)}")

    all_children = []
    all_parents = []
    all_mapping = {}

    logger.info("读取 %d 份中文年报的切片", len(selected))

    for digest, (cf, children) in sorted(selected.items()):
        # 从文件名推断公司名和对应文件
        company = cf.stem.removesuffix("_children")
        parents_file = CHUNKS_DIR / f"{company}_parents.json"
        mapping_file = CHUNKS_DIR / f"{company}_mapping.json"

        # 读取子块
        all_children.extend(children)

        # 读取父块
        if parents_file.exists():
            with open(parents_file, "r", encoding="utf-8") as f:
                parents = json.load(f)
            if any(parent.get("file_sha1") != digest for parent in parents):
                raise ValueError(f"父块与报告指纹不一致，请重跑切片：{parents_file}")
            all_parents.extend(parents)
        else:
            logger.warning(f"{company}: 找不到父块文件 {parents_file}")

        # 读取映射
        if mapping_file.exists():
            with open(mapping_file, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            all_mapping.update(mapping)
        else:
            logger.warning(f"{company}: 找不到映射文件 {mapping_file}")

        logger.info(f"  {company}: {len(children)} 子块")

    logger.info(f"合计: {len(all_children)} 子块, {len(all_parents)} 父块, {len(all_mapping)} 条映射")
    return all_children, all_parents, all_mapping


# ============================================================
# 第二步：BGE-M3 向量化 + FAISS 索引
# ============================================================
def build_faiss_index(children: list[dict], embedder: Embedder) -> faiss.Index:
    """
    对所有子块文本做 embedding，构建 FAISS 索引。

    关键设计决策：
    - 使用 IndexFlatIP（内积搜索）而不是 IndexFlatL2（欧氏距离）
    - 因为 embedder.encode() 做了 L2 归一化，归一化后：
      内积(a·b) = cosine(a,b)
      所以用内积搜索就等价于 cosine 相似度搜索，而且更快
    - IndexFlat 是暴力搜索（精确结果），10833 条数据量用暴力搜索足够了
      （百万级别才需要 IVF 等近似索引）

    返回:
        faiss.Index: 构建好的 FAISS 索引
    """
    logger.info("=" * 60)
    logger.info("开始 BGE-M3 向量化...")
    logger.info(f"  子块总数: {len(children)}")
    logger.info(f"  向量维度: {embedder.dim}")
    logger.info(f"  预计耗时: ~{len(children) / 64 * 10 / 60:.0f} 分钟（CPU）")
    logger.info("=" * 60)

    # 提取所有子块的文本
    texts = [c["text"] for c in children]

    # 批量 embedding（内部有进度条）
    start_time = time.time()
    vectors = embedder.encode(texts, show_progress=True)
    embed_time = time.time() - start_time

    logger.info(f"向量化完成！shape={vectors.shape}, 耗时 {embed_time:.1f}s")

    # 构建 FAISS 索引
    # IndexFlatIP = Flat Index with Inner Product（内积/点积搜索）
    index = faiss.IndexFlatIP(embedder.dim)

    # 把向量加入索引（FAISS 要求 contiguous float32 数组）
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    index.add(vectors)

    logger.info(f"FAISS 索引构建完成！共 {index.ntotal} 条向量")

    return index


# ============================================================
# 第三步：BM25 索引（稀疏检索）
# ============================================================
def build_bm25_index(children: list[dict]) -> tuple[BM25Okapi, list[list[str]]]:
    """
    对所有子块做中文分词，构建 BM25 索引。

    为什么需要 BM25？
    - 向量检索（稠密）擅长语义匹配，但对精确关键词（如"应收账款"）可能不够敏感
    - BM25（稀疏）擅长关键词精确匹配
    - 两者互补 → 混合检索效果 > 单一检索

    中文分词用 jieba：
    - 中文指标通常没有空格分隔，需要分词器
    - jieba 是最常用的中文分词库

    返回:
        bm25: BM25Okapi 索引对象
        tokenized_corpus: 分词后的语料（保存后用，检索时需要用同样的分词方式处理 query）
    """
    logger.info("=" * 60)
    logger.info("构建 BM25 索引（jieba 中文分词）...")
    logger.info("=" * 60)

    # 对所有子块文本做分词
    tokenized_corpus = []
    for c in tqdm(children, desc="jieba 分词"):
        # jieba.lcut() 返回分词列表，如 ["公司", "营业", "收入", "同比", "增长"]
        tokens = jieba.lcut(c["text"])
        # 过滤掉单字符的 token（通常是标点或无意义的字）
        tokens = [t for t in tokens if len(t) > 1]
        tokenized_corpus.append(tokens)

    # 构建 BM25 索引
    # k1 和 b 是 BM25 的两个超参数：
    #   k1=1.5: 控制词频饱和度（一个词出现太多次也不会无限加分）
    #   b=0.75: 控制文档长度归一化（长文档不会因为词多而天然占优）
    bm25 = BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)

    logger.info(f"BM25 索引构建完成！语料数: {len(tokenized_corpus)}")
    return bm25, tokenized_corpus


# ============================================================
# 第四步：保存所有索引文件
# ============================================================
def save_all(
    faiss_index: faiss.Index,
    children: list[dict],
    parents: list[dict],
    mapping: dict,
    bm25: BM25Okapi,
    tokenized_corpus: list[list[str]],
    embed_time: float,
    embedding_model: str,
    report_filenames: dict[str, str],
):
    """
    将所有索引和元数据保存到 index/ 目录。
    """
    logger.info("=" * 60)
    logger.info(f"保存索引文件到: {INDEX_DIR}")
    logger.info("=" * 60)

    # 1. FAISS 索引
    faiss_path = INDEX_DIR / "faiss.index"
    faiss.serialize_index(faiss_index).tofile(faiss_path)
    logger.info(f"  ✓ faiss.index ({faiss_path.stat().st_size / 1024 / 1024:.1f} MB)")

    # 2. 子块元数据（不存 text，text 在父块里通过映射找）
    #    保留检索后需要的信息：ID、公司、来源、页码
    children_meta = []
    for i, c in enumerate(children):
        children_meta.append({
            "index": i,  # FAISS 中的行号（搜索返回的就是这个）
            "child_id": c["child_id"],
            "parent_id": c["parent_id"],
            "company": c["company"],
            "file_sha1": c["file_sha1"],
            "page_nums": c["page_nums"],
            "text": c["text"],  # 保留子块文本，方便调试和 BM25 重建
        })

    meta_path = INDEX_DIR / "children_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(children_meta, f, ensure_ascii=False)
    logger.info(f"  ✓ children_meta.json ({len(children_meta)} 条)")

    # 3. 全部父块（Small-to-Big 用：检索到子块后，通过映射找到父块作为 LLM 上下文）
    parents_path = INDEX_DIR / "parents_all.json"
    with open(parents_path, "w", encoding="utf-8") as f:
        json.dump(parents, f, ensure_ascii=False)
    logger.info(f"  ✓ parents_all.json ({len(parents)} 条)")

    # 4. 子→父映射
    mapping_path = INDEX_DIR / "child_to_parent.json"
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False)
    logger.info(f"  ✓ child_to_parent.json ({len(mapping)} 条)")

    # 5. BM25 索引（用 pickle 序列化整个对象）
    bm25_path = INDEX_DIR / "bm25_corpus.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump({
            "bm25": bm25,
            "tokenized_corpus": tokenized_corpus,
        }, f)
    logger.info(f"  ✓ bm25_corpus.pkl ({bm25_path.stat().st_size / 1024 / 1024:.1f} MB)")

    # 6. 索引元信息（记录构建时间、参数等，方便追溯）
    index_meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "corpus_language": "zh",
        "report_sha1s": sorted({child["file_sha1"] for child in children}),
        "report_years": {digest: explicit_report_year(name) for digest, name in report_filenames.items()},
        "num_children": len(children),
        "num_parents": len(parents),
        "num_mappings": len(mapping),
        "embedding_dim": int(faiss_index.d),
        "embedding_model": embedding_model,
        "faiss_vectors": faiss_index.ntotal,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
        "embed_time_seconds": round(embed_time, 1),
        "companies": sorted(set(c["company"] for c in children)),
    }
    meta_info_path = INDEX_DIR / "index_meta.json"
    with open(meta_info_path, "w", encoding="utf-8") as f:
        json.dump(index_meta, f, ensure_ascii=False, indent=2)
    logger.info(f"  ✓ index_meta.json")


# ============================================================
# 验证：确认索引可以正常工作
# ============================================================
def verify_index(embedder: Embedder | None = None):
    """
    加载已构建的索引，做一个简单的搜索测试。
    确认 FAISS + BM25 都能正常返回结果。
    """
    logger.info("=" * 60)
    logger.info("验证索引...")
    logger.info("=" * 60)

    # 检查文件是否都存在
    required_files = [
        "faiss.index",
        "children_meta.json",
        "parents_all.json",
        "child_to_parent.json",
        "bm25_corpus.pkl",
        "index_meta.json",
    ]
    for fname in required_files:
        fpath = INDEX_DIR / fname
        if not fpath.exists():
            logger.error(f"  ✗ 缺少文件: {fname}")
            return False
        logger.info(f"  ✓ {fname} ({fpath.stat().st_size / 1024:.0f} KB)")

    # 加载 FAISS 并做测试搜索
    logger.info("\n  测试 FAISS 搜索...")
    index = faiss.deserialize_index(np.fromfile(INDEX_DIR / "faiss.index", dtype=np.uint8))
    logger.info(f"    索引向量数: {index.ntotal}")

    # 用一条查询做测试
    test_query = "公司2024年营业收入是多少"
    embedder = embedder or Embedder()
    query_vec = embedder.encode_single(test_query).reshape(1, -1)
    query_vec = np.ascontiguousarray(query_vec, dtype=np.float32)

    scores, indices = index.search(query_vec, 5)
    logger.info(f"    测试查询: '{test_query}'")
    logger.info(f"    Top-5 结果 (cosine 相似度):")

    # 加载子块元数据
    with open(INDEX_DIR / "children_meta.json", "r", encoding="utf-8") as f:
        children_meta = json.load(f)

    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx < 0:
            continue
        meta = children_meta[idx]
        text_preview = meta["text"][:60].replace("\n", " ")
        logger.info(f"    #{rank+1} [{score:.4f}] {meta['company']} p{meta['page_nums']} | {text_preview}...")

    # 测试 BM25
    logger.info("\n  测试 BM25 搜索...")
    with open(INDEX_DIR / "bm25_corpus.pkl", "rb") as f:
        bm25_data = pickle.load(f)
    bm25 = bm25_data["bm25"]

    query_tokens = jieba.lcut(test_query)
    query_tokens = [t for t in query_tokens if len(t) > 1]
    bm25_scores = bm25.get_scores(query_tokens)
    top5_bm25 = np.argsort(bm25_scores)[::-1][:5]

    logger.info(f"    Top-5 BM25 结果:")
    for rank, idx in enumerate(top5_bm25):
        meta = children_meta[idx]
        text_preview = meta["text"][:60].replace("\n", " ")
        logger.info(f"    #{rank+1} [{bm25_scores[idx]:.2f}] {meta['company']} p{meta['page_nums']} | {text_preview}...")

    logger.info("\n  ✓ 索引验证通过！FAISS 和 BM25 均正常工作")
    return True


# ============================================================
# 主入口
# ============================================================
def main():
    # 如果带 --verify 参数，只做验证
    if "--verify" in sys.argv:
        raise SystemExit(0 if verify_index() else 1)

    total_start = time.time()

    # ── Step 1: 加载所有子块 ──
    reports = active_reports()
    children, parents, mapping = load_all_chunks(reports)

    # ── Step 2: BGE-M3 向量化 + FAISS ──
    embedder = Embedder()
    embed_start = time.time()
    faiss_index = build_faiss_index(children, embedder)
    embed_time = time.time() - embed_start

    # ── Step 3: BM25 索引 ──
    bm25, tokenized_corpus = build_bm25_index(children)

    # ── Step 4: 保存所有文件 ──
    save_all(
        faiss_index=faiss_index,
        children=children,
        parents=parents,
        mapping=mapping,
        bm25=bm25,
        tokenized_corpus=tokenized_corpus,
        embed_time=embed_time,
        embedding_model=embedder.model_path,
        report_filenames=reports,
    )

    total_time = time.time() - total_start

    # ── 汇总 ──
    logger.info(f"\n{'='*60}")
    logger.info(f"Phase 4 完成！")
    logger.info(f"  向量化耗时: {embed_time:.1f}s")
    logger.info(f"  总耗时: {total_time:.1f}s")
    logger.info(f"  索引目录: {INDEX_DIR}")
    logger.info(f"{'='*60}")

    # ── Step 5: 自动验证 ──
    logger.info("\n自动验证索引...")
    verify_index(embedder)


if __name__ == "__main__":
    main()
