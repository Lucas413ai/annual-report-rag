"""Compare whole-question and per-company retrieval on the same local index."""

from statistics import mean
from decimal import Decimal

from enterprise_rag_eval.agent_benchmark import check_corpus, required_pages
from src.config import EMBEDDING_MODEL_NAME, RERANKER_MODEL_NAME
from src.pipeline.rag_pipeline import RAGPipeline


def build_metric_probe(benchmark: dict) -> dict:
    """Fix same-year company pairs by stock code before measuring recall."""
    documents = benchmark["documents"]
    years = sorted({doc["report_year"] for doc in documents.values()})
    cases = []
    for year in years:
        report_ids = sorted(code for code, doc in documents.items() if doc["report_year"] == year)
        for first, second in zip(report_ids[::2], report_ids[1::2]):
            left, right = (documents[code]["company"] for code in (first, second))
            for metric, description in (("profit", "归母净利润"), ("assets", "年末总资产")):
                facts = [f"{code}.{metric}" for code in (first, second)]
                if any(key not in benchmark["facts"] for key in facts):
                    raise ValueError(f"扩展测试缺少指标标注：{facts}")
                values = [Decimal(benchmark["facts"][key]["values"][0]) for key in facts]
                cases.append({
                    "id": f"probe-{first}-{second}-{metric}",
                    "category": "comparison",
                    "question": f"比较{left}和{right}在{year}年报告披露的{description}，两者相差多少元？",
                    "operation": "absolute_gap",
                    "unit": "CNY",
                    "expected": str(abs(values[0] - values[1])),
                    "facts": facts,
                    "probe_metric": metric,
                })
    return {**benchmark, "id": f"{benchmark['id']}-metric-probe", "cases": cases}


def evaluate_comparisons(benchmark: dict, pdf_dir, index_dir, top_k: int) -> dict:
    cases = [case for case in benchmark["cases"] if case["category"] == "comparison"]
    if not cases:
        raise ValueError("题库中没有跨公司比较题。")
    check_corpus(benchmark, pdf_dir, index_dir)
    pipeline = RAGPipeline(use_rewrite=False, index_dir=index_dir, top_k=top_k)
    methods = {"whole_query": False, "per_company": True}
    rows = []
    for case in cases:
        gold = required_pages(benchmark, case)
        if not gold:
            raise ValueError(f"跨公司题缺少指定的必要证据页：{case['id']}")
        row = {"id": case["id"], "required": len(gold)}
        if case.get("probe_metric"):
            row["metric"] = case["probe_metric"]
            row["question"] = case["question"]
        for method, use_split in methods.items():
            result = pipeline.search_simple(case["question"], split_comparison=use_split)
            chunks = result["parent_contexts"]
            predicted = {(chunk["file_sha1"], page) for chunk in chunks for page in chunk["page_nums"]}
            row[method] = {
                "found": len(gold & predicted),
                "split": result.get("is_comparison", False),
                "parents": len(chunks),
                "companies": [chunk["company"] for chunk in chunks],
                "candidate_pages": [(chunk["file_sha1"], chunk["page_nums"]) for chunk in chunks],
            }
        rows.append(row)
    return {
        "benchmark": benchmark["id"],
        "scope": "跨公司题的父块检索证据覆盖，关闭生成和生成式查询改写",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "reranker": RERANKER_MODEL_NAME,
        "top_k_parent_chunks": top_k,
        "case_count": len(rows),
        "methods": {
            method: {
                "complete_count": sum(row[method]["found"] == row["required"] for row in rows),
                "mean_required_page_recall": mean(row[method]["found"] / row["required"] for row in rows),
            }
            for method in methods
        },
        "cases": rows,
    }
