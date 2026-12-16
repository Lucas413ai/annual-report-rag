"""执行中文年报评测的语料审计、证据检索诊断、离线评分或在线问答。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from enterprise_rag_eval.agent_benchmark import (
    BENCHMARK, audit_benchmark, check_corpus, load_benchmark, score_predictions,
)
from enterprise_rag_eval.page_retrieval import evaluate_page_retrieval, question_with_history


PROJECT_ROOT = Path(__file__).resolve().parent
PDF_DIR = PROJECT_ROOT / "data" / "raw_pdfs"
VARIANTS = ("baseline", "react", "react-no-verify")


def _write_output(report: dict, output: Path | None) -> None:
    body = json.dumps(report, ensure_ascii=False, indent=2)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(body + "\n")
    else:
        print(body)


def _read_predictions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def run_live(args: argparse.Namespace, benchmark: dict) -> dict:
    from src.config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, INDEX_DIR

    if not DEEPSEEK_API_KEY.strip():
        raise ValueError("在线评测需要配置 DEEPSEEK_API_KEY")
    index_dir = args.index_dir or INDEX_DIR
    check_corpus(benchmark, args.pdf_dir, index_dir)

    from src.agent import ReActAgent
    from src.pipeline.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline(
        use_rewrite=not args.no_rewrite, top_k=args.top_k,
        index_dir=index_dir, lang="zh", thinking=False,
    )
    variants = VARIANTS if args.variant == "all" else (args.variant,)
    agents = {
        variant: ReActAgent(
            pipeline, model=DEEPSEEK_MODEL, pdf_dir=args.pdf_dir,
            max_rounds=args.max_rounds, use_rewrite=not args.no_rewrite,
            verify=variant in ("react", "assistant"),
        )
        for variant in variants if variant != "baseline"
    }
    if "assistant" in variants:
        from src.agent.assistant import AnnualReportAssistant
        from src.finance.store import FinanceStore
        store = FinanceStore(index_dir / "finance.sqlite3")
        if not store.companies():
            raise ValueError("请先运行 python run_finance.py 建立同目录财务库。")
        agents["assistant"] = AnnualReportAssistant(agents["assistant"], store=store)
    cases = list(benchmark["cases"])
    if args.category:
        cases = [case for case in cases if case["category"] in args.category]
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("指定范围内没有可用题目")

    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.predictions.open("x", encoding="utf-8") as stream:
        for index, case in enumerate(cases):
            # 轮换各方案的先后顺序，减少固定次序的缓存、预热和服务波动影响。
            offset = index % len(variants)
            order = variants[offset:] + variants[:offset]
            for variant in order:
                started = perf_counter()
                try:
                    if variant == "baseline":
                        result = pipeline.ask(question_with_history(case))
                    else:
                        result = agents[variant].ask(case["question"], history=case.get("history"))
                except Exception as error:
                    result = {"status": "error", "error_type": type(error).__name__}
                status = result.get("status") or (
                    "insufficient_evidence" if result.get("value") == "N/A" else "answered"
                )
                row = {
                    "id": case["id"], "variant": variant, "status": status,
                    "route": result.get("route", variant),
                    "value": result.get("value"), "answer": result.get("answer"),
                    "references": result.get("references", []),
                    "elapsed_seconds": perf_counter() - started,
                    "model_calls": result.get("model_calls"),
                    "rounds": result.get("rounds"),
                    "usage": result.get("usage"),
                    "trace": result.get("trace"),
                    "error_type": result.get("error_type"), "reason": result.get("reason"),
                    "config": {
                        "benchmark": benchmark["id"], "model": DEEPSEEK_MODEL,
                        "top_k": args.top_k, "max_rounds": args.max_rounds,
                        "use_rewrite": not args.no_rewrite,
                        "token_scope": "baseline_generation" if variant == "baseline" else "agent_controller",
                    },
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(row)
    return score_predictions(benchmark, rows)


def _positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="校验 PDF、证据行及预期值")
    retrieval = sub.add_parser("retrieval", help="比较两种离线页级 BM25 排序")
    comparison = sub.add_parser("comparison", help="对照整句检索与按公司拆解的父块检索")
    score = sub.add_parser("score", help="对已有 JSONL 预测离线评分")
    live = sub.add_parser("run", help="调用已配置的模型，执行在线对照评测")

    for command in (audit, retrieval, comparison, live):
        command.add_argument("--pdf-dir", type=Path, default=PDF_DIR)
    for command in (audit, retrieval, comparison, score, live):
        command.add_argument("--output", type=Path, help="新建 JSON 报告文件")
    for command in (retrieval, comparison, live):
        command.add_argument("--top-k", type=_positive_int, default=8)
    retrieval.add_argument("--include-cases", action="store_true", help="同时写出逐题诊断")
    comparison.add_argument("--index-dir", type=Path, help="覆盖配置的索引路径")
    comparison.add_argument("--metric-probe", action="store_true", help="在同一语料检查归母净利润与总资产")
    score.add_argument("--predictions", type=Path, required=True)
    live.add_argument("--predictions", type=Path, required=True, help="新建 JSONL 预测文件")
    live.add_argument("--index-dir", type=Path, help="覆盖配置的索引路径")
    live.add_argument("--variant", choices=("all", "assistant", *VARIANTS), default="all",
                      help="all 沿用原三组对照。assistant 单独运行飞书和网页共用的问答入口。")
    live.add_argument("--max-rounds", type=_positive_int, default=4)
    live.add_argument("--no-rewrite", action="store_true")
    live.add_argument("--category", action="append", help="可重复指定题型以运行子集")
    live.add_argument("--limit", type=_positive_int)
    live.add_argument("--allow-api", action="store_true", help="明确启用外部模型调用")
    args = parser.parse_args()
    if args.command == "run" and not args.allow_api:
        parser.error("在线模式需要显式传入 --allow-api")

    try:
        benchmark = load_benchmark(args.benchmark)
        if args.command == "run" and args.output and args.output.resolve() == args.predictions.resolve():
            raise ValueError("预测和汇总报告需要使用不同文件")
        if args.output and args.output.exists():
            raise FileExistsError(f"已有报告文件：{args.output}")
        if args.command == "audit":
            report = audit_benchmark(benchmark, args.pdf_dir)
        elif args.command == "retrieval":
            report = evaluate_page_retrieval(benchmark, args.pdf_dir, args.top_k)
            if not args.include_cases:
                report.pop("cases")
        elif args.command == "comparison":
            from enterprise_rag_eval.comparison_retrieval import build_metric_probe, evaluate_comparisons
            from src.config import INDEX_DIR

            case_set = build_metric_probe(benchmark) if args.metric_probe else benchmark
            report = evaluate_comparisons(case_set, args.pdf_dir, args.index_dir or INDEX_DIR, args.top_k)
        elif args.command == "score":
            report = score_predictions(benchmark, _read_predictions(args.predictions))
        else:
            report = run_live(args, benchmark)
        _write_output(report, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
