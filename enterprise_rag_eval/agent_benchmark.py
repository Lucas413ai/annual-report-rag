"""中文年报问答评测的语料校验、答案评分与报告汇总。"""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha1
from pathlib import Path
from statistics import mean
from unicodedata import normalize
import json
import re
from typing import Any


BENCHMARK = Path(__file__).resolve().parent / "cn" / "agent_benchmark.json"
ANSWER_TOLERANCE = Decimal("0.01")
CENT = Decimal("0.01")
COMPANY_SUFFIXES = ("股份有限公司", "有限责任公司", "有限公司")
_MONEY_SCALES = {"万": 10000, "亿": 100000000, "万亿": 1000000000000}


def load_benchmark(path: Path = BENCHMARK) -> dict:
    with path.open(encoding="utf-8") as stream:
        benchmark = json.load(stream)
    if any(not re.search(r"[\u3400-\u9fff]", case["question"]) for case in benchmark["cases"]):
        raise ValueError("评测题须使用中文年报问题。")
    return benchmark


def _compact(text: str) -> str:
    return re.sub(r"[\s,]", "", normalize("NFKC", text))


def _expected_value(benchmark: dict, case: dict) -> str:
    documents = benchmark["documents"]
    facts = [benchmark["facts"][key] for key in case["facts"]]
    operation = case["operation"]
    if operation == "outside_corpus":
        company = _compact(case["absence"]["company"])
        if any(company == _compact(doc["company"]) for doc in documents.values()):
            raise ValueError("公司已包含在基准语料中")
        return "N/A"
    if operation == "missing_report":
        missing = case["absence"]
        document = documents[missing["document"]]
        if document["report_year"] == missing["report_year"]:
            raise ValueError("指定年份的报告已包含在基准语料中")
        return "N/A"
    if operation == "value":
        return facts[0]["values"][0]
    if operation in {"change_amount", "growth_percent"}:
        current, previous = map(Decimal, facts[0]["values"])
        difference = current - previous
        if operation == "growth_percent":
            difference = (difference / previous * 100).quantize(CENT, rounding=ROUND_HALF_UP)
        return str(difference)
    if operation in {"absolute_gap", "higher_revenue"}:
        left, right = facts
        a, b = (Decimal(fact["values"][0]) for fact in (left, right))
        if operation == "absolute_gap":
            return str(abs(a - b))
        if a == b:
            raise ValueError("比较题两家公司收入相同")
        return documents[(left if a > b else right)["document"]]["company"]
    raise ValueError(f"未知的标注运算 {operation}")


def required_pages(benchmark: dict, case: dict) -> set[tuple[str, int]]:
    facts = benchmark["facts"]
    docs = benchmark["documents"]
    return {
        (docs[facts[key]["document"]]["sha1"], facts[key]["page_index"])
        for key in case["facts"]
    }


def check_corpus(benchmark: dict, pdf_dir: Path, index_dir: Path | None = None) -> dict[str, Path]:
    """固定报告文件与内容，避免语料增删导致拒答题或引用标注失效。"""
    from src.pdf_loader.admission import check_report_pdf
    from src.retrieval.index_metadata import chinese_index_metadata

    pdfs = {path.name: path for path in pdf_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"}
    names = {doc["filename"] for doc in benchmark["documents"].values()}
    missing, extra = names - pdfs.keys(), pdfs.keys() - names
    if missing or extra:
        raise ValueError(f"语料文件不一致。缺少 {sorted(missing)}，额外 {sorted(extra)}")
    paths = {}
    for doc_id, metadata in benchmark["documents"].items():
        path = pdfs[metadata["filename"]]
        with path.open("rb") as stream:
            checksum = sha1()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
            digest = checksum.hexdigest()
        if digest != metadata["sha1"]:
            raise ValueError(f"PDF 内容校验失败：{path.name}")
        check_report_pdf(path)
        paths[doc_id] = path
    if index_dir is not None:
        index_meta_path = index_dir / "children_meta.json"
        if not (index_dir / "faiss.index").is_file() or not index_meta_path.is_file():
            raise ValueError(f"索引尚未构建：{index_dir}。请先运行 python run_indexing.py。")
        chinese_index_metadata(index_dir)
        with index_meta_path.open(encoding="utf-8") as stream:
            file_hashes = {record["file_sha1"] for record in json.load(stream)}
        expected = {doc["sha1"] for doc in benchmark["documents"].values()}
        if file_hashes != expected:
            raise ValueError("索引包含的 PDF 与基准语料不一致，请基于标注语料重建索引。")
    return paths


def _has_pdf_anchor(text: str, fact: dict) -> bool:
    label = r"\s*".join(re.escape(char) for char in _compact(fact["label"]))
    values = r"\s+".join(re.escape(_compact(value)) for value in fact["values"])
    raw = normalize("NFKC", text).replace(",", "")
    pattern = label + r"\s*(?:\(\s*元\s*\)\s*)?:?\s*" + values + r"(?![\d.])"
    return re.search(pattern, raw) is not None


def audit_benchmark(benchmark: dict, pdf_dir: Path) -> dict:
    """检查 PDF 版本、证据所在行及每道题的预期计算结果。"""
    import pymupdf

    paths = check_corpus(benchmark, pdf_dir)
    facts_by_doc = defaultdict(list)
    for fact_id, fact in benchmark["facts"].items():
        facts_by_doc[fact["document"]].append((fact_id, fact))
    if set(facts_by_doc) - paths.keys():
        raise ValueError("存在未收录 PDF 的证据标注")
    used_pages = 0
    for doc_id, path in paths.items():
        with pymupdf.open(path) as doc:
            if len(doc) != benchmark["documents"][doc_id]["page_count"]:
                raise ValueError(f"页数校验失败：{path.name}")
            extracted = {}
            for fact_id, fact in facts_by_doc[doc_id]:
                page_index = fact["page_index"]
                if not isinstance(page_index, int) or not 0 <= page_index < len(doc):
                    raise ValueError(f"证据页码超出范围：{fact_id}")
                if page_index not in extracted:
                    page = doc.load_page(page_index)
                    extracted[page_index] = (page.get_text(), page.get_text(sort=True))
                if not any(_has_pdf_anchor(text, fact) for text in extracted[page_index]):
                    raise ValueError(f"PDF 标注行未命中：{fact_id}，PDF 页 {page_index + 1}")
            used_pages += len(extracted)
    ids = set()
    for case in benchmark["cases"]:
        case_id = case["id"]
        if case_id in ids:
            raise ValueError(f"题目标识重复：{case_id}")
        ids.add(case_id)
        if _expected_value(benchmark, case) != case["expected"]:
            raise ValueError(f"预期值与标注不一致：{case_id}")
        if case["unit"] == "missing" and required_pages(benchmark, case):
            raise ValueError(f"拒答题不应要求引用：{case_id}")
        if case["unit"] != "missing" and not required_pages(benchmark, case):
            raise ValueError(f"可回答题必须有证据页：{case_id}")
    return {
        "benchmark": benchmark["id"],
        "documents": len(paths),
        "pdf_pages": sum(doc["page_count"] for doc in benchmark["documents"].values()),
        "evidence_pages": used_pages,
        "audited_facts": len(benchmark["facts"]),
        "cases": len(ids),
        "categories": dict(Counter(case["category"] for case in benchmark["cases"])),
    }


def _number(value: str, unit: str) -> Decimal | None:
    text = _compact(value).strip("。").replace("−", "-").replace("负", "-").lstrip("￥¥")
    direction = -1 if text.startswith(("下降", "减少")) else 1
    text = re.sub(r"^(?:下降|减少|增长|增加|上升|约为|约)", "", text)
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    match = (
        re.fullmatch(r"([+-]?\d+(?:\.\d+)?)(万亿|万|亿)?(?:人民币)?(?:元)?", text)
        if unit == "CNY"
        else re.fullmatch(r"([+-]?\d+(?:\.\d+)?)(?:%)?", text)
    )
    if not match:
        return None
    factor = _MONEY_SCALES.get(match[2], 1) if unit == "CNY" else 1
    number = Decimal(match[1]) * factor
    return -abs(number) if direction == -1 else number


def _company(value: str) -> str:
    name = _compact(value).strip("。")
    for suffix in COMPANY_SUFFIXES:
        name = name.removesuffix(suffix)
    return name.casefold()


def _correct_value(case: dict, value: Any, status: str) -> bool:
    value = re.sub(r"\[\d+\]", "", str(value if value is not None else "")).strip()
    unit = case["unit"]
    if status in {"error", "clarification"}:
        return False
    if unit == "missing":
        return value.casefold() in {"n/a", "na", "无法核实", "无法回答", "证据不足", "未收录"}
    if status == "insufficient_evidence":
        return False
    if unit in {"CNY", "percent"}:
        parsed = _number(value, unit)
        return parsed is not None and abs(parsed - Decimal(case["expected"])) <= ANSWER_TOLERANCE
    if unit == "company":
        return _company(value) == _company(case["expected"])
    if unit == "code":
        return _compact(value).strip("。") == case["expected"]
    raise ValueError(f"未知答案单位：{unit}")


def prediction_pages(references: list[dict]) -> set[tuple[str, int]]:
    result = set()
    for citation in references:
        digest, page = citation.get("pdf_sha1"), citation.get("page_index")
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{40}", digest) and type(page) is int and page >= 0:
            result.add((digest.lower(), page))
        else:
            # 无法定位的引用仍记作一个错误引用。
            result.add(("", -1))
    return result


def score_case(benchmark: dict, case: dict, prediction: dict) -> dict:
    status = prediction.get("status", "answered")
    gold = required_pages(benchmark, case)
    predicted = prediction_pages(prediction.get("references") or [])
    hits = gold & predicted
    correct = _correct_value(case, prediction.get("value"), status)
    return {
        "id": case["id"],
        "category": case["category"],
        "status": status,
        "answer_correct": correct,
        "citation_precision": len(hits) / len(predicted) if predicted else None,
        "required_page_recall": len(hits) / len(gold) if gold else None,
        "all_required_pages": gold <= predicted if gold else None,
        "grounded_correct": correct and predicted == gold,
        "elapsed_seconds": prediction.get("elapsed_seconds"),
        "model_calls": prediction.get("model_calls"),
        "agent_rounds": prediction.get("rounds"),
        "reported_tokens": (prediction.get("usage") or {}).get("total_tokens"),
    }


def _average(rows: list[dict], field: str) -> float | None:
    values = [row[field] for row in rows if row[field] is not None]
    return round(mean(values), 6) if values else None


def _summary(rows: list[dict]) -> dict:
    result = {
        "count": len(rows),
        "errors": sum(row["status"] == "error" for row in rows),
        "clarifications": sum(row["status"] == "clarification" for row in rows),
    }
    for field in (
        "answer_correct", "grounded_correct", "citation_precision", "required_page_recall",
        "all_required_pages", "elapsed_seconds", "model_calls", "agent_rounds", "reported_tokens",
    ):
        result[field] = _average(rows, field)
        result[f"{field}_count"] = sum(row[field] is not None for row in rows)
    return result


def score_predictions(benchmark: dict, predictions: list[dict]) -> dict:
    cases = {case["id"]: case for case in benchmark["cases"]}
    identities = set()
    variants = defaultdict(list)
    for prediction in predictions:
        variant, case_id = prediction["variant"], prediction["id"]
        if case_id not in cases:
            raise ValueError(f"无法识别预测题目：{case_id}")
        identity = (variant, case_id)
        if identity in identities:
            raise ValueError(f"发现重复预测：{variant}/{case_id}")
        identities.add(identity)
        variants[variant].append(score_case(benchmark, cases[case_id], prediction))
    return {
        "benchmark": benchmark["id"],
        "dataset_cases": len(cases),
        "variants": {
            variant: {
                "summary": _summary(rows),
                "by_category": {category: _summary([row for row in rows if row["category"] == category])
                                for category in sorted({row["category"] for row in rows})},
                "scored_cases": rows,
            }
            for variant, rows in sorted(variants.items())
        },
    }
