"""Local, repeatable audit of the assistant; optional, explicitly billed live probes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal
import json
from math import ceil
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from enterprise_rag_eval.agent_benchmark import load_benchmark, required_pages, audit_benchmark
from src.agent.assistant import AnnualReportAssistant
from src.config import DATA_DIR
from src.finance.store import FinanceStore

GROUPS = ("lookup", "calculation", "comparison", "follow_up")


def timing(seconds):
    samples = sorted(x * 1000 for x in seconds)
    return {"count": len(samples), "median_ms": round(median(samples), 4),
            "p95_ms": round(samples[ceil(.95 * len(samples)) - 1], 4),
            "max_ms": round(samples[-1], 4)}


def check(assistant, case, benchmark, history=True):
    start = perf_counter()
    result = assistant.ask(case["question"], case.get("history") if history else [])
    elapsed = perf_counter() - start
    cited = {(r["pdf_sha1"], r["page_index"]) for r in result["references"]}
    value = result["value"]
    correct = False
    if result["status"] == "answered" and isinstance(value, str):
        correct = (value == case["expected"] if case["unit"] == "company"
                   else Decimal(value) == Decimal(case["expected"]))
    exact = cited == required_pages(benchmark, case)
    return dict(id=case["id"], route=result["route"], status=result["status"], value=value,
                correct=correct, exact_pages=exact, model_calls=result["model_calls"],
                pages=sorted(cited), seconds=elapsed)


def offline(store, benchmark, rounds):
    cases = [c for c in benchmark["cases"] if c["category"] in GROUPS]
    assistant = AnnualReportAssistant(store=store)
    rows = [check(assistant, c, benchmark) for c in cases]
    follow = [c for c in cases if c["category"] == "follow_up"]
    no_history = [check(assistant, c, benchmark, False) for c in follow]
    report = dict(
        scope="Full fixed subset of lookup, calculation, comparison and follow_up. No model, network or Feishu.",
        cases=len(rows), categories=dict(Counter(c["category"] for c in cases)),
        correct=sum(r["correct"] for r in rows), exact_pages=sum(r["exact_pages"] for r in rows),
        both=sum(r["exact_pages"] and r["correct"] for r in rows),
        history_ablation={"cases": len(follow), "without_context": dict(Counter(r["status"] for r in no_history)),
                          "with_context_correct": sum(r["correct"] for r in rows if r["id"] in {c["id"] for c in follow})},
        first_pass=timing([r["seconds"] for r in rows]), details=rows,
    )
    # Keep PDF fingerprints warm in both arms. Alternate arm order to reduce drift.
    arms = {"off": AnnualReportAssistant(store=store, cache_size=0), "on": assistant}
    for arm in arms.values():
        for case in cases:
            check(arm, case, benchmark)
    elapsed = {name: [] for name in arms}
    for n in range(rounds):
        for name in (["on", "off"] if n % 2 else ["off", "on"]):
            for case, expected in zip(cases, rows):
                row = check(arms[name], case, benchmark)
                if (row["value"], row["pages"]) != (expected["value"], expected["pages"]):
                    raise ValueError(f"Inconsistent repeated result for {row['id']}")
                elapsed[name].append(row["seconds"])
    report["cache_ablation"] = {name: timing(times) for name, times in elapsed.items()}
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = list(pool.map(lambda c: check(assistant, c, benchmark), cases * 3))
    report["four_threads"] = {"wall_ms": round((perf_counter() - start) * 1000, 3), "cases": len(samples),
                               "correct_with_pages": sum(r["correct"] and r["exact_pages"] for r in samples)}
    return report


def live(store):
    from src.agent import ReActAgent
    from src.config import DEEPSEEK_MODEL, EMBEDDING_MODEL_NAME, RERANKER_MODEL_NAME
    from src.pipeline.rag_pipeline import RAGPipeline

    agent = ReActAgent(RAGPipeline(use_rewrite=False), pdf_dir=DATA_DIR, use_rewrite=False)
    assistant = AnnualReportAssistant(agent, store=store)
    report = {"model": DEEPSEEK_MODEL, "embedding": EMBEDDING_MODEL_NAME,
              "reranker": RERANKER_MODEL_NAME, "rewrite": False, "samples": []}
    for query in ["讲个笑话，关于写毕业论文的。", "晶方科技2025年的营业收入是多少元？",
                  "晶方科技2025年年报披露了哪些经营风险？请列举两项，并说明各自可能带来的影响。",
                  "德明利2025年年报中，营业收入增长的主要原因是什么？请依据管理层披露说明。"]:
        result = assistant.ask(query)
        sample = {key: result[key] for key in ("query", "route", "answer", "status", "reason",
                                               "model_calls", "total_time", "references")}
        sample["tools"] = [[step["tool"], step["status"]] for step in result["trace"]]
        report["samples"].append(sample)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--live", action="store_true", help="发送四条固定示例到助手，可能产生模型费用")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or args.rounds > 100:
        parser.error("Use 1 to 100 rounds.")
    if args.output and args.output.exists():
        parser.error("Use a new output path.")
    benchmark = load_benchmark()
    results = {"timestamp": datetime.now().astimezone().isoformat(), "python": platform.python_version(),
               "os": platform.system(), "audit": audit_benchmark(benchmark, DATA_DIR)}
    with TemporaryDirectory() as folder:
        store = FinanceStore(Path(folder) / "financial.sqlite3")
        for key in ("initial_sync", "incremental_sync"):
            start = perf_counter()
            results[key] = store.sync(DATA_DIR)
            results[key]["ms"] = round((perf_counter() - start) * 1000, 3)
        results["offline"] = offline(store, benchmark, args.rounds)
        if args.live:
            results["live"] = live(store)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(results, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        del results["offline"]["details"]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
