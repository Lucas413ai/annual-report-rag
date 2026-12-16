"""从 PDF 页文本比较不加公司限定和按公司限定的 BM25 检索。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean
from unicodedata import normalize
import re

from enterprise_rag_eval.agent_benchmark import check_corpus, required_pages


def question_with_history(case: dict) -> str:
    history = case.get("history", [])
    if not history:
        return case["question"]
    context = "\n".join(f'{message["role"]}: {message["content"]}' for message in history)
    return f"前文对话：\n{context}\n当前问题：{case['question']}"


def _terms(text: str) -> list[str]:
    compact = re.sub(r"\s+", "", normalize("NFKC", text).casefold())
    tokens = []
    for part in re.findall(r"[\u3400-\u9fff]+|[a-z]+|\d+", compact):
        if "\u3400" <= part[0] <= "\u9fff":
            tokens.extend(part[i:i+2] for i in range(max(1, len(part) - 1)))
        else:
            tokens.append(part)
    return tokens


def _scope_ids(benchmark: dict, case: dict) -> list[str]:
    def mentioned(text):
        names = normalize("NFKC", text)
        positions = []
        for doc_id, metadata in benchmark["documents"].items():
            label = normalize("NFKC", metadata["company"])
            match = names.find(label)
            if match < 0 and label.endswith("A"):
                match = names.find(label[:-1])
            if match >= 0:
                positions.append((match, doc_id))
        return [doc_id for _, doc_id in sorted(positions)]

    named = mentioned(case["question"])
    if named:
        return named
    for message in reversed(case.get("history", [])):
        named = mentioned(message["content"])
        if named:
            return named
    return []


def _scoped_ranking(ranking: list[int], records: list[tuple[str, str, int]], names: list[str], k: int) -> list[int]:
    if not names:
        return ranking[:k]
    candidates = defaultdict(list)
    for index in ranking:
        candidates[records[index][0]].append(index)
    # 在相同的全局 Top-K 预算内，每轮给已识别公司各保留一个候选页。
    balanced = []
    for rank in range(k):
        for doc_id in names:
            if rank < len(candidates[doc_id]):
                balanced.append(candidates[doc_id][rank])
            if len(balanced) == k:
                return balanced
    return balanced


def _metrics(rows: list[dict], k: int, method: str) -> dict:
    return {
        "count": len(rows),
        f"mean_required_page_recall_at_{k}": round(mean(row[method]["recall"] for row in rows), 6),
        f"any_evidence_hit_rate_at_{k}": round(mean(row[method]["any"] for row in rows), 6),
        f"complete_evidence_rate_at_{k}": round(mean(row[method]["complete"] for row in rows), 6),
        "complete_count": sum(row[method]["complete"] for row in rows),
    }


def evaluate_page_retrieval(benchmark: dict, pdf_dir: Path, k: int = 8) -> dict:
    """保证两种排序使用同一页文本、BM25 参数、问题和候选页预算。"""
    import pymupdf
    from rank_bm25 import BM25Okapi

    if type(k) is not int or k < 1:
        raise ValueError("top-k 必须是正整数")
    paths = check_corpus(benchmark, pdf_dir)
    tokenized = []
    records = []
    for doc_id, path in paths.items():
        metadata = benchmark["documents"][doc_id]
        with pymupdf.open(path) as doc:
            for page in doc:
                tokens = _terms(page.get_text(sort=True))
                if tokens:
                    tokenized.append(tokens)
                    records.append((doc_id, metadata["sha1"], page.number))
    bm25 = BM25Okapi(tokenized)
    rows = []
    for case in benchmark["cases"]:
        gold = required_pages(benchmark, case)
        if not gold:
            continue
        values = bm25.get_scores(_terms(question_with_history(case)))
        ranking = sorted(range(len(records)), key=lambda index: (-values[index], index))
        named = _scope_ids(benchmark, case)
        selection = {
            "bm25_global": ranking[:k],
            "bm25_company_scoped": _scoped_ranking(ranking, records, named, k),
        }
        row = {"id": case["id"], "category": case["category"], "scope": named}
        for method, selected in selection.items():
            predicted = {(records[index][1], records[index][2]) for index in selected}
            found = len(predicted & gold)
            row[method] = {"recall": found / len(gold), "any": found > 0, "complete": found == len(gold)}
        rows.append(row)
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    return {
        "benchmark": benchmark["id"],
        "scope": "离线 PDF 页级 BM25 检索诊断，仅测指定证据页覆盖",
        "indexed_pages": len(records),
        "excluded_no_evidence_cases": len(benchmark["cases"]) - len(rows),
        "top_k": k,
        "methods": {
            method: {
                "overall": _metrics(rows, k, method),
                "by_category": {category: _metrics(group, k, method) for category, group in by_category.items()},
            }
            for method in ("bm25_global", "bm25_company_scoped")
        },
        "cases": rows,
    }
