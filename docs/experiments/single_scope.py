"""Replay the non-generative retrieval ablation from the repository root.

python -m docs.experiments.single_scope --output scope-run.json
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from enterprise_rag_eval.agent_benchmark import check_corpus, load_benchmark, required_pages
from enterprise_rag_eval.page_retrieval import question_with_history
from src.config import DATA_DIR, EMBEDDING_MODEL_NAME, INDEX_DIR, RERANKER_MODEL_NAME
from src.pipeline.rag_pipeline import RAGPipeline
from src.pipeline.scope import ReportScope


STAGES = ("global", "scope", "scope_and_table")


class AblationPipeline(RAGPipeline):
    """Only for this offline, single-threaded experiment. Never used by the bot."""

    stage = "scope_and_table"

    def _scope(self, query):
        if self.stage == "global" and not self._decompose_comparison(query)["is_comparison"]:
            return ReportScope()
        return super()._scope(query)

    def _rank_single(self, contexts, query, scope):
        if self.stage != "scope_and_table":
            return self._run_rerank(contexts, query)
        return super()._rank_single(contexts, query, scope)


def summarize(rows, method):
    values = [row[method] for row in rows]
    return {
        "cases": len(rows),
        "complete": sum(item["complete"] for item in values),
        "first_parent_complete": sum(item["first"] for item in values),
        "foreign_parents": sum(item["foreign"] for item in values),
        "parents": sum(len(item["candidates"]) for item in values),
        "median_ms": round(median(item["ms"] for item in values), 3),
    }


def run():
    benchmark = load_benchmark()
    check_corpus(benchmark, DATA_DIR, INDEX_DIR)
    codes = {doc["sha1"]: code for code, doc in benchmark["documents"].items()}
    cases = [case for case in benchmark["cases"] if required_pages(benchmark, case)]
    pipeline = AblationPipeline(use_rewrite=False, top_k=8)
    # Warm up lazy file reads, tokenization and the table directory before timing.
    pipeline.search_simple(question_with_history(cases[0]))
    rows = []
    for number, case in enumerate(cases):
        question = question_with_history(case)
        gold = required_pages(benchmark, case)
        targets = {key for key, _ in gold}
        row = {"id": case["id"], "category": case["category"],
               "gold": sorted((codes[key], page) for key, page in gold)}
        # Rotate the order so the same stage does not always get the cold query.
        offset = number % len(STAGES)
        for stage in STAGES[offset:] + STAGES[:offset]:
            pipeline.stage = stage
            start = perf_counter()
            parents = pipeline.search_simple(question)["parent_contexts"]
            elapsed = (perf_counter() - start) * 1000
            pages = [{(p["file_sha1"], i) for i in p["page_nums"]} for p in parents]
            row[stage] = {
                "complete": int(gold <= set().union(*pages)),
                "first": int(bool(pages) and gold <= pages[0]),
                "foreign": sum(p["file_sha1"] not in targets for p in parents),
                "ms": round(elapsed, 3),
                "candidates": [f"{codes[p['file_sha1']]}:" + ",".join(map(str, p["page_nums"]))
                               for p in parents],
            }
        rows.append(row)
    groups = {
        "all": rows,
        "single": [row for row in rows if row["category"] != "comparison"],
        "comparison": [row for row in rows if row["category"] == "comparison"],
    }
    return {
        "benchmark": benchmark["id"], "reports": len(codes), "excluded_no_gold_page": len(benchmark["cases"]) - len(rows),
        "embedding": EMBEDDING_MODEL_NAME, "reranker": RERANKER_MODEL_NAME, "top_k_parents": 8,
        "query": "question_with_history，不改写，不生成。候选标识为股票代码和从 0 起算的 PDF 页索引。",
        "method": "global 对单企业题使用全库整句检索，scope 仅增加企业及明确报告年度约束，scope_and_table 再增加匹配表格候选与首位保留。十道比较题在三组中均沿用相同拆解分支。",
        "limits": "同一开发题库上的诊断。完整命中指候选父块页码并集覆盖所有指定证据页。页码命中不能证明原文片段含有正确数值，也不能代表回答准确率。单轮本机热索引计时，不含服务网络或模型生成。",
        "summary": {group: {s: summarize(subset, s) for s in STAGES} for group, subset in groups.items()},
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
