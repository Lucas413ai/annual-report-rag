from copy import deepcopy
from pathlib import Path

import pytest

from enterprise_rag_eval.agent_benchmark import (
    audit_benchmark, load_benchmark, required_pages, score_case, score_predictions,
)
from enterprise_rag_eval.page_retrieval import _scope_ids, _scoped_ranking, question_with_history


PDF_DIR = Path(__file__).resolve().parents[1] / "data" / "raw_pdfs"


@pytest.fixture(scope="module")
def benchmark():
    return load_benchmark()


def oracle_prediction(benchmark, case):
    return {
        "id": case["id"],
        "variant": "fixture",
        "value": case["expected"],
        "references": [
            {"pdf_sha1": digest, "page_index": page}
            for digest, page in sorted(required_pages(benchmark, case))
        ],
    }


def test_report_rows_and_gold_values_match_benchmark(benchmark):
    result = audit_benchmark(benchmark, PDF_DIR)
    assert result["documents"] == 11
    assert result["pdf_pages"] == 2136
    assert result["audited_facts"] == 44
    assert result["evidence_pages"] == 26
    assert result["cases"] == 60


def test_benchmark_requires_chinese_questions(tmp_path):
    import pytest

    path = tmp_path / "题目.json"
    path.write_text('{"cases":[{"question":"2025 123456"}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="中文年报"):
        load_benchmark(path)


def test_all_oracle_predictions_are_graded_correctly(benchmark):
    rows = [oracle_prediction(benchmark, case) for case in benchmark["cases"]]
    summary = score_predictions(benchmark, rows)["variants"]["fixture"]["summary"]
    assert summary["answer_correct"] == 1.0
    assert summary["grounded_correct"] == 1.0
    assert summary["all_required_pages_count"] == 54
    assert summary["citation_precision_count"] == 54
    with pytest.raises(ValueError, match="重复"):
        score_predictions(benchmark, rows + rows[:1])


def test_correct_comparison_value_requires_references_from_both_reports(benchmark):
    case = next(case for case in benchmark["cases"] if case["category"] == "comparison")
    row = oracle_prediction(benchmark, case)
    row["references"].pop()
    result = score_case(benchmark, case, row)
    assert result["answer_correct"]
    assert result["required_page_recall"] == 0.5
    assert not result["all_required_pages"]
    assert not result["grounded_correct"]
    row["references"].extend([deepcopy(row["references"][0]), {"pdf_sha1": "f" * 40, "page_index": 0}])
    assert score_case(benchmark, case, row)["citation_precision"] == 0.5


def test_accepted_value_format_preserves_cents_and_leading_zero(benchmark):
    facts = [case for case in benchmark["cases"] if case["category"] in {"calculation", "metadata"}]
    code = next(case for case in facts if case["unit"] == "code" and case["expected"].startswith("0"))
    entry = oracle_prediction(benchmark, code)
    entry["value"] = int(code["expected"])
    assert not score_case(benchmark, code, entry)["answer_correct"]

    case = next(case for case in facts if case["unit"] == "percent" and case["expected"].startswith("-"))
    row = oracle_prediction(benchmark, case)
    row["value"] = f"下降{case['expected'].lstrip('-')}％ [2]"
    assert score_case(benchmark, case, row)["answer_correct"]
    row["value"] = f"{case['expected'].lstrip('-')}%"
    assert not score_case(benchmark, case, row)["answer_correct"]

    value_case = {"id": "zero", "category": "lookup", "unit": "CNY", "expected": "0.00", "facts": []}
    assert score_case(benchmark, value_case, {"value": 0})["answer_correct"]


def test_model_failure_is_not_a_correct_refusal(benchmark):
    case = next(case for case in benchmark["cases"] if case["category"] == "unanswerable")
    row = oracle_prediction(benchmark, case)
    row["status"] = "error"
    assert not score_case(benchmark, case, row)["answer_correct"]
    row["status"] = "clarification"
    assert not score_case(benchmark, case, row)["answer_correct"]
    row["status"] = "insufficient_evidence"
    assert score_case(benchmark, case, row)["answer_correct"]
    row["value"] = ""
    assert not score_case(benchmark, case, row)["answer_correct"]


def test_retrieval_scope_uses_prompts_and_balances_documents(benchmark):
    follow_up = next(case for case in benchmark["cases"] if case["category"] == "follow_up")
    assert "华明装备" in question_with_history(follow_up)
    assert _scope_ids(benchmark, {**follow_up, "facts": []}) == ["002270"]
    references = [("a", "", 0), ("a", "", 1), ("b", "", 0), ("b", "", 1), ("c", "", 0)]
    assert _scoped_ranking([0, 1, 2, 3, 4], references, ["a", "b"], 3) == [0, 2, 1]


def test_legacy_erc_number_suffix_belongs_to_the_matched_value():
    from enterprise_rag_eval.scorer import compare_value, parse_number

    assert parse_number("3.25百万元") == 3_250_000
    assert parse_number("万科约 50 元") == 50
    assert parse_number("同比减少 4.50％") == -4.5
    assert parse_number("1.2e9") == 1_200_000_000
    assert parse_number("[2] １．５亿") == 150_000_000
    assert compare_value("number", ["N/A"], "") == 0
