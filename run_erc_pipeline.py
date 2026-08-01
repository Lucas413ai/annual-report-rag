"""
ERC 英文评测管线（Phase 9 — Task #5）
=====================================
把 20 份 ERC 英文年报 PDF 走一遍完整流程：
    PDF 解析 → 语义切片 → FAISS + BM25 索引 → 保存到 index_erc/

为什么单独写一个脚本而不是复用 run_indexing.py？
1. 公司名来源不同：中文 PDF 文件名里就有公司名（"德明利：2025年年度报告.pdf"），
   英文 PDF 文件名是 SHA1，公司名要从 sha1_company_map.json 查
2. 分词方式不同：中文用 jieba，英文用空格+小写
3. 索引目录不同：英文存 index_erc/，不能覆盖中文的 index/

整体流程（与中文管线对称，方便面试对比讲解）：
    Step 1: 逐份解析 PDF（PyMuPDF 版面感知）→ 存 data/erc_processed/{sha1}.json
    Step 2: 逐份语义切片（BGE-M3 双层）→ 存 data/erc_processed/chunks/
    Step 3: 全量向量化 → FAISS 索引
    Step 4: 全量英文分词 → BM25 索引
    Step 5: 保存所有索引文件到 index_erc/
    Step 6: 验证

用法:
    python run_erc_pipeline.py              # 全流程
    python run_erc_pipeline.py --skip-parse # 跳过 PDF 解析（用已有缓存）
    python run_erc_pipeline.py --verify     # 只验证索引
"""

import sys
import json
import time
import pickle
import re
from pathlib import Path

import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from tqdm import tqdm

# 把项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import (
    ERC_DATA_DIR,          # data/erc_pdfs/
    ERC_PROCESSED_DIR,     # data/erc_processed/
    ERC_CHUNKS_DIR,        # data/erc_processed/chunks/
    ERC_INDEX_DIR,         # index_erc/
    EMBEDDING_DIM,
    BM25_K1,
    BM25_B,
    SEMANTIC_BREAK_THRESHOLD,
)
from src.pdf_loader.loader_en import EnglishPDFLoader
from src.chunking.semantic_chunker import SemanticChunker
from src.chunking.parent_child import ParentChildBuilder
from src.embedding.embedder import Embedder
from src.utils.helpers import get_logger

logger = get_logger("run_erc_pipeline")

# 公司映射文件（SHA1 → 公司名/货币/行业）
SHA1_MAP_PATH = Path(__file__).parent / "enterprise_rag_eval" / "erc" / "sha1_company_map.json"


# ============================================================
# 工具：英文分词（与 SparseRetriever 的 en 模式保持一致）
# ============================================================
def tokenize_en(text: str) -> list[str]:
    """
    英文分词：转小写 → 提取 [a-z0-9]+ → 过滤长度 ≤1 的词。

    重要：建索引和查询检索必须用同一个分词函数，否则匹配不上。
    这里的实现和 src/retrieval/sparse_retriever.py 里 lang="en" 的逻辑完全一致。
    """
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1]


# ============================================================
# Step 1: 解析 20 份英文 PDF → JSON
# ============================================================
def parse_pdfs() -> dict[str, dict]:
    """
    用 PDFLoader 逐份解析英文 PDF，存成 JSON 缓存。

    返回:
        {sha1: {company, file_sha1, pages: [...]}} 字典
    """
    # 加载 SHA1 → 公司名映射
    with open(SHA1_MAP_PATH, "r", encoding="utf-8") as f:
        sha1_map = json.load(f)

    pdf_files = sorted(ERC_DATA_DIR.glob("*.pdf"))
    logger.info(f"发现 {len(pdf_files)} 份英文 PDF，开始解析...")

    # PyMuPDF 英文解析器（无需 GPU，每份只需 2~3 秒）
    loader = EnglishPDFLoader()
    parsed = {}

    for pdf_path in pdf_files:
        sha1 = pdf_path.stem  # 文件名就是 SHA1
        company = sha1_map.get(sha1, {}).get("company_name", sha1)

        out_json = ERC_PROCESSED_DIR / f"{sha1}.json"

        # 如果缓存已存在就跳过（--skip-parse 场景）
        if out_json.exists():
            logger.info(f"  跳过（已存在）: {company}")
            with open(out_json, "r", encoding="utf-8") as f:
                parsed[sha1] = json.load(f)
            continue

        logger.info(f"  解析: {company} ({sha1[:12]}...)")
        # try/except 异常隔离：某一份失败不影响其余 PDF 继续
        try:
            pages = loader.load_pdf(pdf_path)
        except Exception as e:
            logger.error(f"  ✗ {company} 解析异常，跳过: {type(e).__name__}: {e}")
            continue

        if not pages:
            logger.warning(f"  ⚠️ {company} 解析结果为空，跳过")
            continue

        # 构造与中文管线一致的 JSON 结构
        doc = {
            "file_name": pdf_path.name,
            "file_sha1": sha1,
            "company": company,
            "total_pages": len(pages),
            "pages": pages,
        }

        # 存缓存
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False)

        parsed[sha1] = doc
        logger.info(f"    ✓ {len(pages)} 页 → {out_json.name}")

    logger.info(f"PDF 解析完成: {len(parsed)} / {len(pdf_files)} 份")
    return parsed


# ============================================================
# Step 2: 语义切片（复用中文的 SemanticChunker）
# ============================================================
def chunk_all(parsed: dict[str, dict]) -> tuple[list[dict], list[dict], dict[str, str]]:
    """
    对所有英文年报做双层语义切片。

    返回:
        (all_children, all_parents, all_mapping)
    """
    # 模型只加载一次，所有公司共用（GPU）
    logger.info("初始化 SemanticChunker（加载 BGE-M3 模型，约 2 秒）...")
    chunker = SemanticChunker()
    builder = ParentChildBuilder()

    all_children = []
    all_parents = []
    all_mapping = {}

    for sha1, doc in parsed.items():
        company = doc["company"]
        pages = doc["pages"]
        logger.info(f"{'='*50}")
        logger.info(f"切片: {company} ({len(pages)} 页)")

        # 缓存检查：已切过的直接读缓存，跳过 embedding（省 GPU 时间）
        children_cache = ERC_CHUNKS_DIR / f"{company}_children.json"
        parents_cache = ERC_CHUNKS_DIR / f"{company}_parents.json"
        if children_cache.exists() and parents_cache.exists():
            logger.info(f"  ⏩ 跳过切片（读缓存）")
            cached_children = json.load(open(children_cache, encoding="utf-8"))
            cached_parents = json.load(open(parents_cache, encoding="utf-8"))
            for c in cached_children:
                all_children.append({
                    "child_id": c.get("child_id", ""),
                    "parent_id": c.get("parent_id", ""),
                    "text": c.get("text", ""),
                    "company": c.get("company", company),
                    "file_sha1": c.get("file_sha1", sha1),
                    "page_nums": c.get("page_nums", []),
                })
                all_mapping[c.get("child_id", "")] = c.get("parent_id", "")
            for p in cached_parents:
                all_parents.append({
                    "parent_id": p.get("parent_id", ""),
                    "text": p.get("text", ""),
                    "company": p.get("company", company),
                    "file_sha1": p.get("file_sha1", sha1),
                    "page_nums": p.get("page_nums", []),
                })
            continue

        start = time.time()
        parent_chunks, child_chunks = chunker.chunk_document(
            pages=pages,
            company=company,
            file_sha1=sha1,
            parent_threshold=SEMANTIC_BREAK_THRESHOLD,
        )
        elapsed = time.time() - start

        if not parent_chunks:
            logger.warning(f"  ⚠️ {company} 切片结果为空")
            continue

        # 保存到 ERC_CHUNKS_DIR（与中文的 CHUNKS_DIR 隔离）
        stats = builder.save(
            child_chunks=child_chunks,
            parent_chunks=parent_chunks,
            company=company,
            output_dir=ERC_CHUNKS_DIR,
        )

        # 累积到全局列表（用于后续建索引）
        for c in child_chunks:
            all_children.append({
                "child_id": c.child_id,
                "parent_id": c.parent_id,
                "text": c.text,
                "company": c.company,
                "file_sha1": c.file_sha1,
                "page_nums": c.page_nums,
            })
        for p in parent_chunks:
            all_parents.append({
                "parent_id": p.parent_id,
                "text": p.text,
                "company": p.company,
                "file_sha1": p.file_sha1,
                "page_nums": p.page_nums,
            })
        for c in child_chunks:
            all_mapping[c.child_id] = c.parent_id

        logger.info(
            f"  ✓ {company}: {stats['num_parents']} 父块, "
            f"{stats['num_children']} 子块 ({elapsed:.1f}s)"
        )

    logger.info(
        f"切片汇总: {len(all_parents)} 父块, "
        f"{len(all_children)} 子块, {len(all_mapping)} 映射"
    )
    return all_children, all_parents, all_mapping


# ============================================================
# Step 3: FAISS 索引（稠密向量）
# ============================================================
def build_faiss(children: list[dict], embedder: Embedder) -> faiss.Index:
    """对所有子块做 BGE-M3 向量化，构建 FAISS 内积索引。"""
    logger.info("=" * 60)
    logger.info(f"BGE-M3 向量化（{len(children)} 个子块，GPU）...")
    logger.info("=" * 60)

    texts = [c["text"] for c in children]
    start = time.time()
    vectors = embedder.encode(texts, show_progress=True)
    logger.info(f"向量化完成: shape={vectors.shape}, 耗时 {time.time()-start:.1f}s")

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    logger.info(f"FAISS 索引: {index.ntotal} 条向量")
    return index


# ============================================================
# Step 4: BM25 索引（英文分词）
# ============================================================
def build_bm25(children: list[dict]) -> tuple[BM25Okapi, list[list[str]]]:
    """
    对所有子块做英文分词，构建 BM25 索引。

    与中文管线的唯一区别：用 tokenize_en（空格+小写）而非 jieba。
    """
    logger.info("=" * 60)
    logger.info("构建 BM25 索引（英文分词）...")
    logger.info("=" * 60)

    tokenized_corpus = []
    for c in tqdm(children, desc="英文分词"):
        tokenized_corpus.append(tokenize_en(c["text"]))

    bm25 = BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)
    logger.info(f"BM25 索引: {len(tokenized_corpus)} 条语料")
    return bm25, tokenized_corpus


# ============================================================
# Step 5: 保存所有索引文件到 index_erc/
# ============================================================
def save_all(
    faiss_index: faiss.Index,
    children: list[dict],
    parents: list[dict],
    mapping: dict,
    bm25: BM25Okapi,
    tokenized_corpus: list[list[str]],
    embed_time: float,
):
    """与 run_indexing.py 的 save_all 对称，但写到 index_erc/。"""
    logger.info("=" * 60)
    logger.info(f"保存索引到: {ERC_INDEX_DIR}")
    logger.info("=" * 60)

    # 1. FAISS
    faiss_path = ERC_INDEX_DIR / "faiss.index"
    faiss.write_index(faiss_index, str(faiss_path))
    logger.info(f"  ✓ faiss.index ({faiss_path.stat().st_size/1024/1024:.1f} MB)")

    # 2. 子块元数据
    children_meta = [
        {
            "index": i,
            "child_id": c["child_id"],
            "parent_id": c["parent_id"],
            "company": c["company"],
            "file_sha1": c["file_sha1"],
            "page_nums": c["page_nums"],
            "text": c["text"],
        }
        for i, c in enumerate(children)
    ]
    with open(ERC_INDEX_DIR / "children_meta.json", "w", encoding="utf-8") as f:
        json.dump(children_meta, f, ensure_ascii=False)
    logger.info(f"  ✓ children_meta.json ({len(children_meta)} 条)")

    # 3. 父块
    with open(ERC_INDEX_DIR / "parents_all.json", "w", encoding="utf-8") as f:
        json.dump(parents, f, ensure_ascii=False)
    logger.info(f"  ✓ parents_all.json ({len(parents)} 条)")

    # 4. 映射
    with open(ERC_INDEX_DIR / "child_to_parent.json", "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False)
    logger.info(f"  ✓ child_to_parent.json ({len(mapping)} 条)")

    # 5. BM25
    bm25_path = ERC_INDEX_DIR / "bm25_corpus.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "tokenized_corpus": tokenized_corpus}, f)
    logger.info(f"  ✓ bm25_corpus.pkl ({bm25_path.stat().st_size/1024/1024:.1f} MB)")

    # 6. 元信息
    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "ERC round2 samples (English)",
        "num_pdfs": len(set(c["file_sha1"] for c in children)),
        "num_children": len(children),
        "num_parents": len(parents),
        "embedding_dim": EMBEDDING_DIM,
        "faiss_vectors": faiss_index.ntotal,
        "bm25_lang": "en",
        "embed_time_seconds": round(embed_time, 1),
        "companies": sorted(set(c["company"] for c in children)),
    }
    with open(ERC_INDEX_DIR / "index_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    logger.info(f"  ✓ index_meta.json")


# ============================================================
# Step 6: 验证
# ============================================================
def verify_index():
    """加载 index_erc/ 做一次英文测试查询。"""
    logger.info("=" * 60)
    logger.info("验证 ERC 英文索引...")
    logger.info("=" * 60)

    required = ["faiss.index", "children_meta.json", "parents_all.json",
                "child_to_parent.json", "bm25_corpus.pkl", "index_meta.json"]
    for fname in required:
        p = ERC_INDEX_DIR / fname
        if not p.exists():
            logger.error(f"  ✗ 缺少: {fname}")
            return False
        logger.info(f"  ✓ {fname} ({p.stat().st_size/1024:.0f} KB)")

    # FAISS 测试
    logger.info("\n  FAISS 测试查询: 'total revenue 2022'")
    index = faiss.read_index(str(ERC_INDEX_DIR / "faiss.index"))
    embedder = Embedder()
    qv = np.ascontiguousarray(embedder.encode_single("total revenue 2022").reshape(1, -1), dtype=np.float32)
    scores, indices = index.search(qv, 5)

    with open(ERC_INDEX_DIR / "children_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx < 0:
            continue
        m = meta[idx]
        logger.info(f"    #{rank+1} [{score:.4f}] {m['company']} p{m['page_nums']} | {m['text'][:60]}...")

    # BM25 测试
    logger.info("\n  BM25 测试查询: 'total revenue 2022'")
    with open(ERC_INDEX_DIR / "bm25_corpus.pkl", "rb") as f:
        bm25 = pickle.load(f)["bm25"]
    bm_scores = bm25.get_scores(tokenize_en("total revenue 2022"))
    top5 = np.argsort(bm_scores)[::-1][:5]
    for rank, idx in enumerate(top5):
        m = meta[idx]
        logger.info(f"    #{rank+1} [{bm_scores[idx]:.2f}] {m['company']} p{m['page_nums']} | {m['text'][:60]}...")

    logger.info("\n  ✓ ERC 索引验证通过！")
    return True


# ============================================================
# 主入口
# ============================================================
def main():
    if "--verify" in sys.argv:
        verify_index()
        return

    skip_parse = "--skip-parse" in sys.argv
    total_start = time.time()

    # ── Step 1: 解析 PDF ──
    if skip_parse:
        logger.info("跳过 PDF 解析，加载已有缓存...")
        parsed = {}
        for jf in sorted(ERC_PROCESSED_DIR.glob("*.json")):
            with open(jf, "r", encoding="utf-8") as f:
                doc = json.load(f)
            parsed[doc["file_sha1"]] = doc
        logger.info(f"加载了 {len(parsed)} 份缓存")
    else:
        parsed = parse_pdfs()

    if not parsed:
        logger.error("没有可处理的数据！")
        sys.exit(1)

    # ── Step 2: 语义切片 ──
    children, parents, mapping = chunk_all(parsed)

    # ── Step 3: FAISS ──
    embedder = Embedder()
    embed_start = time.time()
    faiss_index = build_faiss(children, embedder)
    embed_time = time.time() - embed_start

    # ── Step 4: BM25 ──
    bm25, tokenized_corpus = build_bm25(children)

    # ── Step 5: 保存 ──
    save_all(faiss_index, children, parents, mapping,
             bm25, tokenized_corpus, embed_time)

    total_time = time.time() - total_start
    logger.info(f"\n{'='*60}")
    logger.info(f"ERC 管线完成！")
    logger.info(f"  向量化耗时: {embed_time:.1f}s")
    logger.info(f"  总耗时: {total_time:.1f}s")
    logger.info(f"  索引目录: {ERC_INDEX_DIR}")
    logger.info(f"{'='*60}")

    # ── Step 6: 验证 ──
    verify_index()


if __name__ == "__main__":
    main()
