"""
Embedding 向量化模块
====================
使用 BGE-M3 模型将文本转换为 1024 维稠密向量。

核心概念：
- Embedding（嵌入）：把一段文字变成一组数字（向量），语义相近的文字向量也相近
- BGE-M3：智源研究院的多语言 embedding 模型，中英文效果都很好
- 支持 GPU 加速（RTX 4060 Laptop）

使用方式：
    embedder = Embedder()
    vectors = embedder.encode(["你好世界", "hello world"])
    # vectors.shape = (2, 1024)
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DEVICE,
    EMBEDDING_DIM,
    TABLE_EMBED_MAX_CHARS,
)


class Embedder:
    """BGE-M3 文本向量化器

    加载本地 BGE-M3 模型，将文本批量转换为 1024 维向量。
    支持自动分批处理，避免一次性加载过多文本导致内存溢出。
    长文本（如大表格）会自动截断后再编码，防止 CUDA OOM。
    """

    def __init__(self, model_path: str = None, device: str = None, batch_size: int = 32):
        """
        初始化 Embedder，加载 BGE-M3 模型。

        参数:
            model_path: 模型路径（默认从 config.py 读取本地路径）
            device: 运行设备，"cpu" 或 "cuda"（默认从 config 读取）
            batch_size: 每批处理多少条文本（GPU 8GB 建议 32）
        """
        self.model_path = model_path or EMBEDDING_MODEL_NAME
        self.device = device or EMBEDDING_DEVICE
        self.batch_size = batch_size
        self.dim = EMBEDDING_DIM  # BGE-M3 输出维度固定 1024

        print(f"[Embedder] 正在加载 BGE-M3 模型...")
        print(f"  模型路径: {self.model_path}")
        print(f"  运行设备: {self.device}")
        print(f"  批量大小: {self.batch_size}")

        # 加载模型（第一次会慢，之后有缓存会快很多）
        self.model = SentenceTransformer(self.model_path, device=self.device)

        print(f"[Embedder] 模型加载完成！输出维度: {self.dim}")

    def encode(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """
        将一批文本转换为向量。

        重要：超过 TABLE_EMBED_MAX_CHARS 的长文本会被截断后再编码。
        这不会丢失信息——完整文本仍然保存在 chunk 中，
        截断只影响 embedding 向量的计算（BGE-M3 对超长文本效果也会下降）。

        参数:
            texts: 文本列表，如 ["公司营收增长20%", ...]
            show_progress: 是否显示进度条

        返回:
            numpy 数组，shape = (len(texts), 1024)
            每一行是一个文本的向量表示
        """
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, self.dim)

        # 截断过长文本，防止 CUDA OOM
        safe_texts = [
            t[:TABLE_EMBED_MAX_CHARS] if len(t) > TABLE_EMBED_MAX_CHARS else t
            for t in texts
        ]

        # SentenceTransformer.encode() 内部会自动分批处理
        # normalize_embeddings=True 表示做 L2 归一化
        #   归一化后，两个向量的内积就等于 cosine 相似度
        #   这样 FAISS 用内积搜索就等价于 cosine 搜索，速度更快
        vectors = self.model.encode(
            safe_texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2 归一化 → 内积 = cosine
            convert_to_numpy=True,
        )

        return vectors.astype(np.float32)  # FAISS 要求 float32

    # 单条查询的向量缓存（避免相同问题重复过 GPU）
    # 用类变量而非实例变量：同一个进程里多个 Embedder 实例共享缓存
    # 256 条 × 1024 维 × 4 字节 ≈ 1MB 内存，完全无压力
    _query_cache: dict[str, np.ndarray] = {}
    _CACHE_MAX_SIZE = 256

    def encode_single(self, text: str) -> np.ndarray:
        """
        将单条文本转换为向量（查询时用）。

        内置缓存：相同文本直接返回之前的结果，不重复调用 GPU。
        典型场景：用户在 Web 界面反复问同一个问题、或 Multi-Query 改写
        后其中一条恰好等于原始问题。

        参数:
            text: 一条文本

        返回:
            numpy 数组，shape = (1024,)
        """
        # 查缓存：命中则直接返回（O(1)，微秒级）
        if text in self._query_cache:
            return self._query_cache[text]

        # 未命中：正常计算
        vec = self.encode([text], show_progress=False)
        result = vec[0]  # 取出唯一的一行

        # 存入缓存（超过上限时清空重来，简单粗暴但有效）
        if len(self._query_cache) >= self._CACHE_MAX_SIZE:
            self._query_cache.clear()
        self._query_cache[text] = result

        return result
