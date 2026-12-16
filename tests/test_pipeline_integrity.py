"""Regression tests for request isolation and local retrieval integrity."""

import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import faiss
import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from src.chunking.parent_child import ParentChildBuilder
from src.chunking.semantic_chunker import SemanticChunker
from src.pipeline.comparison import comparison_rerank
from src.pipeline.metric_utils import build_metric_keywords, child_matches_company
from src.pipeline.rag_pipeline import RAGPipeline
from src.query_rewriting.comparison_decomposer import ComparisonDecomposer
from src.retrieval.context_expander import ContextExpander
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.sparse_retriever import SparseRetriever


class TestEmbedder:
    __test__ = False
    model_path = "test-model"

    def encode_single(self, query):
        return np.array([1, 0], dtype=np.float32)

    def encode(self, texts, **kwargs):
        return np.tile(self.encode_single("示例"), (len(texts), 1))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def fake_generation(query, contexts):
    return {
        "answer": query, "value": query,
        "references": [], "cited_indices": [],
        "timing": 0, "usage": {},
    }


def test_rewrite_override_does_not_escape_concurrent_request(monkeypatch):
    pipeline = RAGPipeline(use_rewrite=True)
    start_generation, finish_generation = Event(), Event()

    def generate(query, contexts):
        if query == "no rewrite":
            start_generation.set()
            assert finish_generation.wait(timeout=5)
        return fake_generation(query, contexts)

    monkeypatch.setattr(pipeline, "search_simple", lambda q: {"parent_contexts": [{"mode": "simple"}]})
    monkeypatch.setattr(pipeline, "search", lambda q, **kw: {"parent_contexts": [{"mode": "full"}]})
    pipeline._qa_generator = SimpleNamespace(generate=generate)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(pipeline.ask, "no rewrite", False)
        try:
            assert start_generation.wait(timeout=5)
            normal = pool.submit(pipeline.ask, "default rewrite").result(timeout=5)
            assert normal["parent_contexts"] == [{"mode": "full"}]
            assert pipeline.use_rewrite is True
        finally:
            finish_generation.set()
        assert first.result(timeout=5)["parent_contexts"] == [{"mode": "simple"}]


@pytest.mark.parametrize("extra_citations", [
    [],
    [{"company": "乙公司", "page_index": 7, "pdf_sha1": "b" * 40},
     {"company": "乙公司", "page_index": 9, "pdf_sha1": "c" * 40}],
])
def test_baseline_fails_closed_when_comparison_lacks_scoped_evidence(monkeypatch, extra_citations):
    pipeline = RAGPipeline(use_rewrite=False)
    search = {
        "parent_contexts": [], "comparison_companies": ["甲公司", "乙公司"],
        "comparison_report_ids": ["a" * 40, "b" * 40],
    }
    monkeypatch.setattr(pipeline, "search_simple", lambda query: search)

    def generate(query, contexts, *, comparison_companies):
        assert comparison_companies == ["甲公司", "乙公司"]
        return {
            **fake_generation("甲公司", contexts),
            "references": [{"company": "甲公司", "page_index": 3, "pdf_sha1": "a" * 40}, *extra_citations],
        }

    pipeline._qa_generator = SimpleNamespace(generate=generate)
    result = pipeline.ask("比较甲公司和乙公司营业收入")
    assert result["status"] == "insufficient_evidence"
    assert result["reason"] == "incomplete_comparison_evidence"
    assert result["answer"] == "N/A" and result["references"] == []


def test_baseline_allocates_a_page_to_each_cited_parent_without_inventing_pages():
    from src.generator.qa_generator import QAGenerator

    generator = QAGenerator.__new__(QAGenerator)
    parents = [
        {"file_sha1": "a" * 40, "page_nums": [3, 4]},
        {"file_sha1": "b" * 40, "page_nums": [5]},
        {"file_sha1": "c" * 40, "page_nums": []},
    ]
    pages = [ref["page_index"] for ref in generator._build_references([1, 3, 2], parents)]
    assert pages == [3, 5]
    assert generator._build_references([3], parents) == []


def test_comparison_limits_both_retrieval_and_summary_to_the_requested_reports(tmp_path):
    documents = [
        ("甲公司", "2024", "a" * 40),
        ("甲公司", "2025", "b" * 40),
        ("乙公司", "2024", "c" * 40),
        ("乙公司", "2025", "d" * 40),
    ]
    children = []
    for number, (company, year, digest) in enumerate(documents):
        children.append({
            "child_id": f"child-{number}", "parent_id": f"parent-{number}",
            "company": company, "file_sha1": digest, "page_nums": [3],
            "text": f"主要会计数据和财务指标，{year}年营业收入为 1,000.00 元",
        })
    write_json(tmp_path / "children_meta.json", children)
    write_json(tmp_path / "parents_all.json", children)
    write_json(tmp_path / "child_to_parent.json", {
        child["child_id"]: child["parent_id"] for child in children
    })
    write_json(tmp_path / "index_meta.json", {
        "corpus_language": "zh", "companies": ["甲公司", "乙公司"],
        "report_years": {digest: year for _, year, digest in documents},
    })
    index = faiss.IndexFlatIP(2)
    index.add(np.tile(np.array([[1, 0]], dtype=np.float32), (len(documents), 1)))
    faiss.serialize_index(index).tofile(tmp_path / "faiss.index")
    corpus = [["营业", "收入", year] for _, year, _ in documents]
    with (tmp_path / "bm25_corpus.pkl").open("wb") as stream:
        pickle.dump({"bm25": BM25Okapi(corpus), "tokenized_corpus": corpus}, stream)

    pipeline = RAGPipeline(use_rewrite=False, index_dir=tmp_path)
    pipeline._embedder = TestEmbedder()
    pipeline._reranker = SimpleNamespace(rerank=lambda query, contexts, top_n: contexts[:top_n])
    result = pipeline.search_simple("比较甲公司和乙公司的2025年报中谁的2024年营业收入更高？")
    selected = {"b" * 40, "d" * 40}
    assert set(result["comparison_report_ids"]) == selected
    assert result["queries_used"] == ["甲公司 2024 营业收入", "乙公司 2024 营业收入"]
    assert {child["file_sha1"] for child in result["child_results"]} == selected
    assert {parent["file_sha1"] for parent in result["parent_contexts"]} == selected

    missing = pipeline.search_simple("比较甲公司和乙公司的2023年报告中的营业收入")
    assert missing["comparison_report_ids"] == [] and missing["parent_contexts"] == []
    assert pipeline.comparison_report_ids("比较甲公司和乙公司2025年营业收入") is None
    assert pipeline.comparison_report_ids("比较甲公司和乙公司2025年报告期末总资产") is None


def test_use_index_keeps_same_corpus_until_request_releases_it(monkeypatch):
    pipeline = RAGPipeline()
    retrieval_started, finish_retrieval, switch_attempted = Event(), Event(), Event()

    def blocking_retrieve(queries):
        assert pipeline.index_dir == "年报一"
        retrieval_started.set()
        assert finish_retrieval.wait(timeout=5)
        return [{"company": "test"}]

    def assert_context_same_corpus(results):
        assert pipeline.index_dir == "年报一"
        return []

    def retrieve():
        with pipeline.use_index("年报一"):
            return pipeline.search_simple("营业收入")

    def switch_corpus():
        switch_attempted.set()
        pipeline.switch_index("年报二")

    monkeypatch.setattr(pipeline, "_run_hybrid_retrieval", blocking_retrieve)
    monkeypatch.setattr(pipeline, "_run_context_expansion", assert_context_same_corpus)
    with ThreadPoolExecutor(max_workers=2) as pool:
        query = pool.submit(retrieve)
        switch = None
        try:
            assert retrieval_started.wait(timeout=5)
            switch = pool.submit(switch_corpus)
            assert switch_attempted.wait(timeout=5)
            assert not switch.done()
        finally:
            finish_retrieval.set()
        assert query.result(timeout=5)["child_results"] == [{"company": "test"}]
        switch.result(timeout=5)
    assert (pipeline.index_dir, pipeline.lang) == ("年报二", "zh")
    with pytest.raises(ValueError, match="仅支持中文"):
        pipeline.switch_index("其他", "invalid")


@pytest.fixture
def local_index(tmp_path):
    path = tmp_path / "年报索引"
    path.mkdir()
    index = faiss.IndexFlatIP(2)
    index.add(np.eye(2, dtype=np.float32))
    faiss.serialize_index(index).tofile(path / "faiss.index")
    rows = [
        {"child_id": f"child-{i}", "parent_id": f"parent-{i}", "company": "示例公司",
         "file_sha1": f"report-{i}", "page_nums": [i], "text": f"年度报告第{i}页"}
        for i in range(2)
    ]
    write_json(path / "children_meta.json", rows)
    write_json(path / "index_meta.json", {"corpus_language": "zh", "embedding_model": "test-model", "embedding_dim": 2})
    return path, rows


def test_dense_can_read_unicode_directory_and_returns_owned_page_lists(local_index):
    path, _ = local_index
    retriever = DenseRetriever(TestEmbedder(), index_dir=path)
    result = retriever.search("营业收入", top_k=30)
    assert [row["child_id"] for row in result] == ["child-0", "child-1"]
    result[0]["page_nums"].append(200)
    assert retriever.search("营业收入")[0]["page_nums"] == [0]


def test_retrievers_reject_model_mismatch_or_missing_language(local_index):
    path, _ = local_index
    embedder = TestEmbedder()
    embedder.model_path = "other-model"
    with pytest.raises(ValueError, match="索引模型"):
        DenseRetriever(embedder, index_dir=path)

    write_json(path / "index_meta.json", {"embedding_dim": 2})
    with pytest.raises(ValueError, match="中文年报索引"):
        DenseRetriever(embedder, index_dir=path)
    (path / "bm25_corpus.pkl").touch()
    with pytest.raises(ValueError, match="中文年报索引"):
        SparseRetriever(index_dir=path)
    (path / "index_meta.json").unlink()
    with pytest.raises(ValueError, match="中文年报索引"):
        DenseRetriever(embedder, index_dir=path)


def test_dense_rejects_mismatched_child_count(local_index):
    path, rows = local_index
    write_json(path / "children_meta.json", rows[:1])
    with pytest.raises(ValueError, match="FAISS 向量与子块元数据不一致"):
        DenseRetriever(TestEmbedder(), index_dir=path)


def test_sparse_reuses_metadata_and_rejects_divergent_corpus(local_index):
    path, rows = local_index
    corpus = [["营业", "收入"], ["净利润", "亏损"]]
    with (path / "bm25_corpus.pkl").open("wb") as stream:
        pickle.dump({"bm25": BM25Okapi(corpus), "tokenized_corpus": corpus}, stream)
    sparse = SparseRetriever(path, children_meta=rows)
    assert sparse.children_meta is rows
    assert sparse.search("") == []
    with pytest.raises(ValueError, match="BM25 语料与子块元数据不一致"):
        SparseRetriever(path, children_meta=rows[:1])


def test_context_expansion_uses_legacy_mapping_and_checks_source(local_index):
    path, children = local_index
    parent = {**children[0], "text": "页面上下文"}
    write_json(path / "parents_all.json", [parent])
    write_json(path / "child_to_parent.json", {"child-0": "parent-0"})
    expander = ContextExpander(path)
    wrong_source = {**children[1], "parent_id": "parent-0"}
    legacy_hit = {key: value for key, value in children[0].items() if key != "parent_id"}
    result = expander.expand([wrong_source, legacy_hit])
    assert len(result) == 1
    assert [hit["child_id"] for hit in result[0]["hit_children"]] == ["child-0"]
    result[0]["page_nums"].append(100)
    assert expander.expand([legacy_hit])[0]["page_nums"] == [0]


def test_multi_query_duplicate_does_not_repeat_fusion_or_retrieval(monkeypatch):
    with pytest.raises(ValueError, match="中文年报"):
        HybridRetriever(dense_retriever=object(), sparse_retriever=object(), lang="invalid")
    hybrid = HybridRetriever(dense_retriever=object(), sparse_retriever=object())
    calls = []

    def search(query, top_k):
        calls.append(query)
        return [{"child_id": "common", "rrf_score": 0.4}]

    monkeypatch.setattr(hybrid, "search", search)
    results = hybrid.search_multi_query([" 营收 ", "营收", "", "历年营收"])
    assert calls == ["营收", "历年营收"]
    assert results[0]["rrf_score"] == pytest.approx(2 / 61)


def test_comparison_batches_reranking_and_keeps_company_and_metric_coverage():
    evidence = [
        {"company": "甲集团", "score": 9, "text": "公司基本情况"},
        {"company": "甲集团科技", "score": 8, "text": "公司基本情况"},
        {"company": "乙公司", "score": 7, "text": "公司基本情况"},
        {"company": "甲集团", "score": 4, "text": "总资产: 120.4 万元"},
        {"company": "甲集团科技", "score": 3, "text": "总资产: 240.8 万元"},
        {"company": "乙公司", "score": 2, "text": "总资产: 360.9 万元"},
    ]
    calls = []

    def rerank(query, contexts, top_n):
        calls.append(top_n)
        return sorted(contexts, key=lambda block: block["score"], reverse=True)[:top_n]

    result = comparison_rerank(
        SimpleNamespace(rerank=rerank), evidence, "哪家公司的总资产最低",
        ["甲集团", "甲集团科技", "乙公司"], metric="总资产", top_k=3,
    )
    assert calls == [len(evidence)]
    assert [block["company"] for block in result] == ["甲集团", "甲集团科技", "乙公司"]
    assert [block["score"] for block in result] == [4, 3, 2]


def test_metric_matching_preserves_chinese_synonyms_and_report_attribution():
    assert {"总资产", "资产总额", "营业收入", "营收"}.issubset(
        build_metric_keywords("资产总额和营收")
    )
    other_report = {"company": "乙公司", "text": "本期收购了甲集团的业务。"}
    assert not child_matches_company(other_report, "甲集团")
    assert not child_matches_company({"company": "甲集团科技"}, "甲集团")
    assert "研发费用" in build_metric_keywords("研究与开发费用")


def test_comparison_uses_chinese_company_inventory_and_normalized_metric():
    decomposer = ComparisonDecomposer()
    inventory = ["陕国投Ａ", "顺络电子", "顺络"]
    result = decomposer.detect("陕国投A与“顺络电子”2025年营业（总）收入相差多少？", inventory)
    assert result["is_comparison"]
    assert result["per_company_queries"] == ["陕国投Ａ 2025 营业收入", "顺络电子 2025 营业收入"]
    assert not decomposer.detect("陕国投和顺络电子2024年与2025年营业收入有何差异？", inventory)["is_comparison"]


@pytest.mark.parametrize("query, metric_year, report_year, split", [
    ("对比甲公司和乙公司２０２５年报披露的2024年营业收入", "2024", "2025", True),
    ("按2025年度报告，比较甲公司和乙公司2024年营业收入", "2024", "2025", True),
    ("比较甲公司和乙公司的2025年的年度报告中的营业收入", "2025", "2025", True),
    ("比较甲公司和乙公司2024年的报表所列营业收入", "2024", "", True),
    ("比较甲公司和乙公司2024年报告期间的营业收入", "2024", "", True),
    ("比较甲公司和乙公司2024、2025年报中的营业收入", "", "", False),
    ("对比甲公司2025年报和乙公司的2024年营业收入", "2024", "", False),
    ("对比甲公司2024年营业收入和乙公司2025年报的营业收入", "2024", "", False),
])
def test_report_year_and_metric_year_are_distinguished(query, metric_year, report_year, split):
    result = ComparisonDecomposer().detect(query, ["甲公司", "乙公司"])
    assert (result["year"], result["report_year"], result["is_comparison"]) == (metric_year, report_year, split)


def test_same_company_keeps_two_single_sentence_reports(tmp_path):
    chunker = SemanticChunker(embedder=TestEmbedder())
    with pytest.raises(ValueError, match="以中文为主"):
        chunker.chunk_document([{"page_num": 1, "text": "2025 123,456.78"}], "无正文", "d" * 40)
    builder = ParentChildBuilder()
    pages = [{"page_num": 3, "text": "企业主营产品为电子元件。"}]
    identifiers = ["a" * 40, "b" * 40]
    for document_id in identifiers:
        parents, children = chunker.chunk_document(pages, "示例公司", document_id)
        assert len(parents) == len(children) == 1
        assert parents[0].parent_id == f"{document_id}_p0000"
        assert children[0].parent_id == parents[0].parent_id
        assert parents[0].page_nums == [3]
        builder.save(children, parents, "示例公司", tmp_path, document_id=document_id)

    assert sorted(file.name for file in tmp_path.glob("*_children.json")) == [
        f"{document_id}_children.json" for document_id in identifiers
    ]
