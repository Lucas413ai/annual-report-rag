"""
全局配置文件
============
集中管理所有路径、模型参数、API 配置。
其他模块统一从这里读取配置，避免硬编码。
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

# ============================================================
# 项目路径
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent  # 项目根目录
DATA_DIR = PROJECT_ROOT / "data" / "raw_pdfs"  # 原始 PDF 存放目录
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"  # 预处理缓存目录
INDEX_DIR = PROJECT_ROOT / "index"  # FAISS 索引存放目录
LOG_DIR = PROJECT_ROOT / "logs"  # 日志目录

# 切片输出目录（Phase 3 生成的父子块数据存放处）
CHUNKS_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"

# ── ERC 英文评测专用路径（Phase 9）──
# 与中文年报完全隔离，互不干扰
ERC_DATA_DIR = PROJECT_ROOT / "data" / "erc_pdfs"          # 20 份英文年报 PDF
ERC_PROCESSED_DIR = PROJECT_ROOT / "data" / "erc_processed" # 英文解析缓存
ERC_CHUNKS_DIR = PROJECT_ROOT / "data" / "erc_processed" / "chunks"  # 英文切片
ERC_INDEX_DIR = PROJECT_ROOT / "index_erc"                  # 英文独立索引

# 确保必要目录存在
for d in [PROCESSED_DIR, INDEX_DIR, LOG_DIR, CHUNKS_DIR,
          ERC_PROCESSED_DIR, ERC_CHUNKS_DIR, ERC_INDEX_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# DeepSeek API 配置
# ============================================================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# ============================================================
# Embedding 模型配置（BGE-M3）
# ============================================================
# 使用 ModelScope 下载到本地的模型路径（避免每次联网从 HuggingFace 拉取）
# 如果换电脑或重新下载，需要更新这个路径
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    r"C:\Users\刘子俊\.cache\modelscope\models\BAAI--bge-m3\snapshots\master",
)
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cuda")  # 默认用 GPU（RTX 4060 Laptop）
EMBEDDING_DIM = 1024  # BGE-M3 输出向量维度是 1024

# ============================================================
# Reranker 模型配置
# ============================================================
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

# ============================================================
# 切片参数（Phase 3 会用到）
# ============================================================
# 父块（Parent Chunk）：粒度大，作为 LLM 上下文
PARENT_CHUNK_SIZE = 800  # 父块目标大小（字符数）
PARENT_CHUNK_OVERLAP = 100  # 父块重叠窗口

# 子块（Child Chunk）：粒度小，用于向量检索
CHILD_CHUNK_SIZE = 200  # 子块目标大小（字符数）
CHILD_CHUNK_OVERLAP = 50  # 子块重叠窗口

# 语义切分的相似度阈值（低于此值认为是主题转换点）
SEMANTIC_BREAK_THRESHOLD = 0.5  # 父块阈值（较低 → 块较大，主题级）
CHILD_SEMANTIC_THRESHOLD = 0.75  # 子块阈值（较高 → 切得更细，段落级）

# 大表格保护：超过此字符数的表格在 embedding 时截断
# （BGE-M3 最大支持 8192 tokens，但长文本 embedding 质量也会下降）
# 表格完整文本仍然保留在 chunk 中，只是 embedding 用截断版本
TABLE_EMBED_MAX_CHARS = 1500

# ============================================================
# 检索参数（Phase 5 会用到）
# ============================================================
DENSE_TOP_K = 30  # 稠密检索取前 K 条
SPARSE_TOP_K = 30  # 稀疏检索取前 K 条
HYBRID_TOP_K = 40  # 混合检索融合后保留条数
RERANK_TOP_N = 8  # Rerank 后取前 N 条作为最终上下文

# Reranker（Cross-Encoder）能接受的最大 token 长度
# 父块目标大小约 800 字符 ≈ 400~500 tokens，再加上 query 和特殊符号，
# 512 偶尔会截断长父块/长表格，导致 Cross-Encoder 看到不完整内容、打分不准。
# 提到 768 给长父块留足余量；bge-reranker-v2-m3 本身支持到 8192，768 完全安全。
RERANKER_MAX_LENGTH = 768

# ============================================================
# LLM 生成参数（Phase 7 会用到）
# ============================================================
LLM_TEMPERATURE = 0.1  # 低温度，让答案更确定
LLM_MAX_TOKENS = 2048  # 最大生成 token 数

# ============================================================
# BM25 参数
# ============================================================
BM25_K1 = 1.5  # BM25 词频饱和参数
BM25_B = 0.75  # BM25 文档长度归一化参数
