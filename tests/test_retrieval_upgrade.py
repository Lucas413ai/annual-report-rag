"""Scope, table selection and concurrent read regressions without model downloads."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from src.pipeline.rag_pipeline import RAGPipeline
from src.pipeline.scope import resolve_scope
from src.pipeline.table_evidence import TableEvidence
from src.retrieval.context_expander import ContextExpander
from src.retrieval.hybrid_retriever import HybridRetriever


COMPANIES = ["华甲", "华甲科技", "乙信息Ａ"]
REPORTS = [("华甲", "2025"), ("华甲科技", "2024"), ("华甲科技", "2025"), ("乙信息Ａ", "2024")]


def block(n):
    company, year = REPORTS[n]
    return {
        "parent_id": f"p{n}", "child_id": f"c{n}", "company": company,
        "file_sha1": str(n) * 40, "page_nums": [n + 1],
        "text": f"主要会计数据和财务指标 | {year}年 | {int(year)-1}年 | 营业收入 | 1,400.00 | 900.00 |",
    }


@pytest.fixture
def pipeline(tmp_path):
    rows = [block(i) for i in range(len(REPORTS))]
    model = RAGPipeline(index_dir=tmp_path, use_rewrite=False)
    model._index_metadata = {
        "companies": COMPANIES,
        "report_years": {row["file_sha1"]: year for row, (_, year) in zip(rows, REPORTS)},
    }

    def search(query, top_k, *, rows=None):
        selected = range(len(REPORTS)) if rows is None else rows
        return [dict(block(i), score=1.0, rank=rank) for rank, i in enumerate(selected[:top_k], 1)]

    model._hybrid_retriever = HybridRetriever(
        dense_retriever=SimpleNamespace(children_meta=rows, search=search),
        sparse_retriever=SimpleNamespace(search=search),
    )
    expander = ContextExpander.__new__(ContextExpander)
    expander.parents = {r["parent_id"]: r for r in rows}
    model._context_expander = expander
    model._reranker = SimpleNamespace(
        rerank=lambda q, parents, top_n: [dict(p, rerank_score=p["best_rrf_score"]) for p in parents[:top_n]]
    )
    return model


def test_scope_survives_rewrites_and_year_filter_precedes_both_channels(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "_run_query_rewriting",
                        lambda *args, **kwargs: (["华甲 2024", "乙信息A 营收"], None))
    result = pipeline.search("华甲科技２０２５年报中的2024年营业收入", use_rewrite=True)
    assert {hit["parent_id"] for hit in result["child_results"]} == {"p2"}
    assert {p["parent_id"] for p in result["parent_contexts"]} == {"p2"}
    hit = result["child_results"][0]
    assert (hit["dense_rank"], hit["sparse_rank"]) == (1, 1)
    scope = pipeline._scope("华甲科技2024年报告期末的总资产")
    assert scope.report_year == ""
    bare_year = pipeline.search_simple("华甲科技2024年的营业收入")
    assert {hit["parent_id"] for hit in bare_year["child_results"]} == {"p1", "p2"}


@pytest.mark.parametrize("query", [
    "华甲2024年报中的营业收入", "华甲科技2021年报披露的营收", "请问外部股份的营业收入",
    "查询外部股份2025年报的营收", "华甲与外部股份的营业收入谁更高", "比较外部股份和华甲的营收",
])
def test_missing_report_does_not_fall_back_to_another_source(pipeline, query):
    result = pipeline.search_simple(query)
    assert not result["parent_contexts"]
    assert not result["child_results"]


def test_no_false_rejection_for_financial_terms():
    assert not resolve_scope("现金流和归母净利润的关系", COMPANIES).unavailable
    assert not resolve_scope("所有公司的营业收入是多少", COMPANIES).unavailable


def test_mixed_period_risk_question_and_react_reference_validation(pipeline):
    query = "对比华甲科技2025年报和乙信息A2024年报的风险"
    result = pipeline.search_simple(query)
    assert [p["parent_id"] for p in result["parent_contexts"]] == ["p2", "p3"]
    refs = [dict(company=block(i)["company"], pdf_sha1=block(i)["file_sha1"]) for i in range(4)]
    assert pipeline.evidence_in_scope(query, [refs[2], refs[3]])
    assert not pipeline.evidence_in_scope(query, [refs[1], refs[3]])
    assert not pipeline.evidence_in_scope(query, [refs[2]])
    assert not pipeline.evidence_in_scope("华甲科技2025年报", [refs[2], refs[0]])
    assert pipeline.evidence_in_scope("华甲科技的2024年营业收入", [refs[2]])


def test_expansion_rejects_corrupt_company_metadata(pipeline):
    hit = block(0)
    hit["company"] = "乙信息Ａ"
    assert pipeline._context_expander.expand([hit]) == []


def test_generator_validates_against_the_captured_index(pipeline, tmp_path):
    def generate(question, contexts):
        pipeline.switch_index(tmp_path / "another")
        return {
            "answer": "已核对", "value": "已核对", "status": "answered",
            "references": [dict(company="华甲科技", pdf_sha1=block(2)["file_sha1"], page_index=3)],
            "cited_indices": [1], "timing": 0, "usage": {},
        }

    pipeline._qa_generator = SimpleNamespace(generate=generate)
    assert pipeline.ask("华甲科技2025年报的营业收入")["status"] == "answered"


def test_table_directory_selects_continuation_and_ignores_quarter_and_other_year():
    first = block(2)
    first["text"] = "| 2025年末 | 2024年末 | 总资产 | 3,000.00 | 2,000.00 |"
    quarter = dict(first, text="| 第一季度 | 总资产 | 100.00 |")
    previous = dict(first, file_sha1=block(1)["file_sha1"])
    tables = TableEvidence({"old": previous, "q": quarter, "current": first})
    assert tables.select("2025年度报告的总资产", "华甲科技", {first["file_sha1"]}) == [("current", first)]
    assert not tables.select("第一季度总资产", "华甲科技", None)
    assert not tables.select("总资产减少的原因", "华甲科技", None)


def test_concurrent_users_cannot_change_the_other_company_or_mutate_index(pipeline):
    def run(n):
        company, year = REPORTS[n]
        result = pipeline.search_simple(f"{company}{year}年报营业收入")
        assert [b["parent_id"] for b in result["parent_contexts"]] == [f"p{n}"]
        result["parent_contexts"][0]["page_nums"].append(650)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, list(range(len(REPORTS))) * 5))
    assert all(650 not in b["page_nums"] for b in pipeline._context_expander.parents.values())
    assert pipeline._table_evidence is not None
    pipeline.reload_retriever()
    assert pipeline._table_evidence is None


def test_hybrid_channels_overlap_and_propagate_errors():
    dense_started, sparse_started = Event(), Event()

    def dense(*args, **kwargs):
        dense_started.set()
        assert sparse_started.wait(3)
        return []

    def sparse(*args, **kwargs):
        sparse_started.set()
        assert dense_started.wait(3)
        raise ValueError("index mismatch")

    retriever = HybridRetriever(SimpleNamespace(search=dense), SimpleNamespace(search=sparse))
    with pytest.raises(ValueError, match="index mismatch"):
        retriever.search("测试查询")
