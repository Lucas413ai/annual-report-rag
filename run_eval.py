"""使用中文年报基础题库运行 RAG 基线评测。"""

import argparse
from pathlib import Path

from enterprise_rag_eval.evaluate import Evaluator, load_answers, load_questions
from src.config import DEEPSEEK_API_KEY, INDEX_DIR, PROJECT_ROOT
from src.utils.helpers import get_logger


logger = get_logger("run_eval")
DATASET_DIR = PROJECT_ROOT / "enterprise_rag_eval" / "cn"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("cn",), default="cn", help=argparse.SUPPRESS)
    parser.add_argument("--limit", type=int, help="只运行前 N 题")
    parser.add_argument("--no-rewrite", action="store_true", help="关闭查询改写")
    parser.add_argument(
        "--answers", type=Path, default=DATASET_DIR / "answers.json", help="标准答案文件",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DATASET_DIR / "results",
        help="预测和评分报告目录",
    )
    parser.add_argument("--top-k", type=int, help="最终上下文数量")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须是正整数")
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k 必须是正整数")
    if not (INDEX_DIR / "faiss.index").exists():
        parser.error("请先运行 python run_chunking.py 和 python run_indexing.py 构建中文年报索引")
    if DEEPSEEK_API_KEY.strip() in {"", "your_api_key_here"}:
        parser.error("请配置 DEEPSEEK_API_KEY 后再运行生成模型评测")

    questions = load_questions(DATASET_DIR / "questions.json")
    answers = load_answers(args.answers)
    if not answers:
        logger.warning("未加载标准答案，本次只生成候选答案。")
    evaluator = Evaluator(index_dir=INDEX_DIR, use_rewrite=not args.no_rewrite, top_k=args.top_k)
    evaluator.run(
        questions=questions, answers=answers, output_dir=args.output_dir, limit=args.limit,
    )
    logger.info("评测结果：%s", args.output_dir)


if __name__ == "__main__":
    main()
