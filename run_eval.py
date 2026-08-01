"""
评测主入口（Phase 9）
======================
一条命令跑 ERC 英文评测或中文年报评测。

用法:
    # ERC 英文评测（40 题，用 index_erc/）
    python run_eval.py --suite erc

    # ERC 只跑前 5 题（快速验证流程）
    python run_eval.py --suite erc --limit 5

    # ERC 关闭 Query 改写（更快，省 API）
    python run_eval.py --suite erc --no-rewrite

    # 中文年报评测（用 index/）
    python run_eval.py --suite cn

    # 指定标准答案文件
    python run_eval.py --suite erc --answers enterprise_rag_eval/erc/answers.json

流程说明：
    1. 根据 --suite 选择索引目录 + 语言 + 题目文件
    2. 加载标准答案（如果有）
    3. 逐题问答 → 评分 → 生成报告
    4. 结果存到 enterprise_rag_eval/{suite}/results/

注意：
    - 第一次跑会加载所有模型（Embedding + Reranker），约 30 秒
    - 每题要调用 DeepSeek API（Query 改写 + 答案生成），40 题约 5-15 分钟
    - 中途断了重跑会自动跳过已答的题（断点续跑）
"""

import sys
import argparse
from pathlib import Path

# 把项目根目录加入 sys.path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ERC_INDEX_DIR, INDEX_DIR
from src.utils.helpers import get_logger

from enterprise_rag_eval.evaluate import (
    Evaluator,
    load_questions,
    load_answers,
)

logger = get_logger("run_eval")


# ============================================================
# 两套评测的配置
# ============================================================
# 每套评测指定：索引目录、语言、题目文件、默认答案文件
SUITES = {
    "erc": {
        "index_dir": ERC_INDEX_DIR,        # index_erc/（英文独立索引）
        "lang": "en",                       # 英文分词 + 英文 Prompt
        "questions": PROJECT_ROOT / "enterprise_rag_eval" / "erc" / "questions.json",
        "answers": PROJECT_ROOT / "enterprise_rag_eval" / "erc" / "answers.json",
        "results_dir": PROJECT_ROOT / "enterprise_rag_eval" / "erc" / "results",
        "desc": "ERC 英文年报评测（20份PDF, 40题）",
    },
    "cn": {
        "index_dir": INDEX_DIR,            # index/（中文索引，默认）
        "lang": "zh",                       # 中文分词 + 中文 Prompt
        "questions": PROJECT_ROOT / "enterprise_rag_eval" / "cn" / "questions.json",
        "answers": PROJECT_ROOT / "enterprise_rag_eval" / "cn" / "answers.json",
        "results_dir": PROJECT_ROOT / "enterprise_rag_eval" / "cn" / "results",
        "desc": "中文年报评测（11份PDF）",
    },
}


def main():
    parser = argparse.ArgumentParser(
        description="RAG 知识库评测工具（Phase 9）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run_eval.py --suite erc                 # ERC 英文全量评测
  python run_eval.py --suite erc --limit 5       # 只跑前5题（试流程）
  python run_eval.py --suite erc --no-rewrite    # 关闭Query改写（更快）
  python run_eval.py --suite cn                  # 中文年报评测
        """,
    )
    parser.add_argument(
        "--suite", choices=["erc", "cn"], default="erc",
        help="评测套件：erc=英文年报, cn=中文年报（默认 erc）",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="只跑前 N 题（调试用，默认全部）",
    )
    parser.add_argument(
        "--no-rewrite", action="store_true",
        help="关闭 Query 改写（更快、省 API，但准确率可能略降）",
    )
    parser.add_argument(
        "--answers", type=str, default=None,
        help="标准答案文件路径（默认用套件自带的）",
    )
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="最终上下文数量（默认用 config 的 RERANK_TOP_N=8）",
    )
    args = parser.parse_args()

    # ── 取套件配置 ──
    suite = SUITES[args.suite]
    logger.info("=" * 60)
    logger.info(f"评测套件: {suite['desc']}")
    logger.info(f"索引目录: {suite['index_dir']}")
    logger.info(f"语言: {suite['lang']}")
    logger.info(f"Query改写: {'关闭' if args.no_rewrite else '开启'}")
    logger.info("=" * 60)

    # ── 检查题目文件 ──
    if not suite["questions"].exists():
        logger.error(f"题目文件不存在: {suite['questions']}")
        sys.exit(1)

    # ── 检查索引是否已构建 ──
    if not (suite["index_dir"] / "faiss.index").exists():
        logger.error(f"索引尚未构建: {suite['index_dir']}")
        if args.suite == "erc":
            logger.error("请先运行: python run_erc_pipeline.py")
        else:
            logger.error("请先运行: python run_indexing.py")
        sys.exit(1)

    # ── 加载题目和标准答案 ──
    questions = load_questions(suite["questions"])
    logger.info(f"加载题目: {len(questions)} 题")

    answers_path = Path(args.answers) if args.answers else suite["answers"]
    answers = load_answers(answers_path)
    if answers:
        logger.info(f"加载标准答案: {len(answers)} 题 → {answers_path}")
    else:
        logger.warning(
            "⚠️ 没有标准答案！将只产出候选答案（不评分）。\n"
            "   候选答案存到 results/predictions.json，人工标注后存为 answers.json，\n"
            "   再重跑本命令即可评分。"
        )

    # ── 初始化评测器 ──
    evaluator = Evaluator(
        index_dir=suite["index_dir"],
        lang=suite["lang"],
        use_rewrite=not args.no_rewrite,
        top_k=args.top_k,
    )

    # ── 跑评测 ──
    report = evaluator.run(
        questions=questions,
        answers=answers,
        output_dir=suite["results_dir"],
        limit=args.limit,
    )

    logger.info(f"\n✅ 评测完成！结果目录: {suite['results_dir']}")
    logger.info(f"   - predictions.json : 每题的详细预测（含检索上下文）")
    logger.info(f"   - report.json      : 汇总评分报告")


if __name__ == "__main__":
    main()
