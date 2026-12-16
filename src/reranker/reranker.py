"""
Cross-Encoder 重排序器（Reranker）
====================================
对检索候选进行精排，大幅提升最终上下文的相关性。

核心原理：
- 检索阶段（Bi-Encoder）：query 和 doc 分别编码为向量，算余弦相似度
  → 速度快，但精度有限（query 和 doc 没有交互）
- 重排阶段（Cross-Encoder）：把 (query, doc) 拼在一起送入 Transformer
  → 逐对精算相关性分数，精度远高于 Bi-Encoder
  → 但速度慢（每对都要过一次完整模型），所以只在少量候选上用

使用场景：
- 混合检索 + Small-to-Big 后得到 ~15-25 个父块候选
- Cross-Encoder 逐对打分 → 按分数降序 → 取 Top-N 作为 LLM 上下文
- GPU 上 25 个候选 < 1 秒，完全可接受

模型：BAAI/bge-reranker-v2-m3（用于中文年报段落排序）
"""

import time
import logging
from typing import Optional

from src.embedding.embedder import resolve_device

from src.config import RERANKER_MODEL_NAME, RERANK_TOP_N, EMBEDDING_DEVICE, RERANKER_MAX_LENGTH

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Cross-Encoder 重排序器

    加载 bge-reranker-v2-m3 模型，对 (query, 父块文本) 逐对计算相关性分数，
    按分数降序返回 Top-N 结果。

    属性:
        model: CrossEncoder 模型实例
        device: 运行设备（cuda / cpu）
        top_n: 默认返回的结果数量
    """

    def __init__(self, model_name: str = None, device: str = None, top_n: int = None):
        """
        初始化 Reranker。

        参数:
            model_name: 模型路径或名称（默认从 config 读取）
            device: 运行设备（默认从 config 读取，有 GPU 就用 cuda）
            top_n: 默认返回 Top-N 条（默认 RERANK_TOP_N=8）
        """
        self.model_name = model_name or RERANKER_MODEL_NAME
        self.device = device or EMBEDDING_DEVICE
        self.top_n = top_n or RERANK_TOP_N

        if self.model_name.lower() == "none":
            self.model = None
            self.device = "cpu"
            return

        from sentence_transformers import CrossEncoder

        self.device = resolve_device(self.device)
        logger.info(f"[Reranker] 加载模型: {self.model_name}")
        logger.info(f"[Reranker] 设备: {self.device}")

        # 加载 Cross-Encoder 模型
        # CrossEncoder 内部会自动处理 tokenize + forward + 输出分数
        start = time.time()
        self.model = CrossEncoder(
            self.model_name,
            device=self.device,
            # max_length 从 config 读取（默认 768）。
            # 父块目标 ~800 字符，旧值 512 会截断长父块/表格导致打分不准，
            # 768 给长块留足余量（bge-reranker-v2-m3 支持到 8192，安全）。
            max_length=RERANKER_MAX_LENGTH,
        )
        load_time = time.time() - start
        logger.info(f"[Reranker] 模型加载完成 ({load_time:.1f}s)")

    def rerank(
        self,
        query: str,
        parent_contexts: list[dict],
        top_n: Optional[int] = None,
    ) -> list[dict]:
        """
        对父块候选集进行 Cross-Encoder 重排序。

        参数:
            query: 用户原始问题
            parent_contexts: Small-to-Big 扩展后的父块列表
                每条必须包含 "text" 字段
            top_n: 返回前 N 条（默认 self.top_n）

        返回:
            重排序后的父块列表（原 dict 上追加 "rerank_score" 字段），
            按 rerank_score 降序排列，截取前 top_n 条。
        """
        if not parent_contexts:
            logger.warning("[Reranker] 输入为空，直接返回")
            return []

        top_n = top_n or self.top_n
        start = time.time()
        if self.model is None:
            return [
                {**context, "rerank_score": float(context.get("best_rrf_score", 0))}
                for context in parent_contexts[:top_n]
            ]

        # ── Step 1: 构建 (query, doc) 对 ──
        # CrossEncoder.predict() 接受 [[query, doc1], [query, doc2], ...]
        pairs = [[query, p["text"]] for p in parent_contexts]

        # ── Step 2: 批量计算相关性分数 ──
        # 返回值是 float 数组，分数越高越相关
        # bge-reranker-v2-m3 的分数范围大约在 [-10, 10]，无固定归一化
        scores = self.model.predict(
            pairs,
            batch_size=32,       # GPU 上可以大一点，CPU 建议 8-16
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        ranked = [
            {**context, "rerank_score": float(score)}
            for context, score in zip(parent_contexts, scores, strict=True)
        ]
        ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
        result = ranked[:top_n]

        elapsed = time.time() - start
        logger.info(
            f"[Reranker] 完成: {len(parent_contexts)} 候选 → Top-{len(result)}, "
            f"耗时 {elapsed:.2f}s, "
            f"最高分 {result[0]['rerank_score']:.3f}, "
            f"最低分 {result[-1]['rerank_score']:.3f}"
        )

        return result

    def rerank_with_details(
        self,
        query: str,
        parent_contexts: list[dict],
        top_n: Optional[int] = None,
    ) -> dict:
        """
        带详细信息的重排序（适合调试和面试展示）。

        返回:
            {
                "results": list[dict],      # 重排后的 Top-N 父块
                "all_scores": list[dict],   # 所有候选的分数（含排名变化）
                "timing": float,            # 耗时
                "num_candidates": int,      # 候选总数
            }
        """
        if not parent_contexts:
            return {"results": [], "all_scores": [], "timing": 0, "num_candidates": 0}

        top_n = top_n or self.top_n
        start = time.time()

        original_ranks = {context["parent_id"]: number
                          for number, context in enumerate(parent_contexts, 1)}
        ranked = self.rerank(query, parent_contexts, top_n=len(parent_contexts))
        all_scores = []
        for new_rank, context in enumerate(ranked, 1):
            previous = original_ranks[context["parent_id"]]
            all_scores.append({
                "parent_id": context["parent_id"],
                "company": context.get("company", "N/A"),
                "rerank_score": context["rerank_score"],
                "pre_rerank_rank": previous,
                "post_rerank_rank": new_rank,
                "rank_change": previous - new_rank,
            })

        return {
            "results": ranked[:top_n],
            "all_scores": all_scores,
            "timing": time.time() - start,
            "num_candidates": len(parent_contexts),
        }
