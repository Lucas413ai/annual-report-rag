"""Regressions for credential-free execution and document isolation."""

import numpy as np
import pytest

from src.embedding.embedder import Embedder, HASHING_MODEL
from src.pdf_loader.admission import check_report_pdf
from src.pdf_loader.loader import PageDocument, PDFLoader
from src.reranker.reranker import CrossEncoderReranker


def test_hashed_vectors_are_deterministic_and_cache_safe():
    embedder = Embedder(HASHING_MODEL)
    other = Embedder(HASHING_MODEL)
    text = "华明装备2025年营业收入"
    expected = other.encode_single(text)
    actual = embedder.encode_single(text)
    np.testing.assert_allclose(actual, expected)
    assert np.isclose(np.linalg.norm(actual), 1)
    actual[:] = 0
    np.testing.assert_allclose(embedder.encode_single(text), expected)


def test_optional_reranker_keeps_order_without_mutating_the_candidates():
    reranker = CrossEncoderReranker(model_name="none")
    candidates = [
        {"parent_id": "p1", "text": "公司 A", "best_rrf_score": 0.1},
        {"parent_id": "p2", "text": "公司 B", "best_rrf_score": 0.08},
    ]
    details = reranker.rerank_with_details("营业收入", candidates, top_n=1)
    assert details["results"][0]["parent_id"] == "p1"
    assert [entry["rank_change"] for entry in details["all_scores"]] == [0, 0]
    assert "rerank_score" not in candidates[0]


def test_parse_cache_uses_file_identity_for_reports_from_one_company(tmp_path):
    loader = PDFLoader(tmp_path)
    paths = []
    for year, digest in [(2024, "a" * 40), (2025, "b" * 40)]:
        metadata = {
            "file_name": f"示例公司：{year}年年度报告.pdf",
            "company": "示例公司",
            "file_sha1": digest,
            "total_pages": 1,
        }
        pages = [PageDocument(page_num=0, text=f"{year} 报告", tables=[], metadata=metadata)]
        path = loader.save_to_json(pages, tmp_path)
        assert path == tmp_path / f"{digest}.json"
        paths.append(path)
    assert len(set(paths)) == 2
    assert len(PDFLoader.load_all_from_json(tmp_path)) == 2


def test_pdf_continuation_row_survives_parse_and_chunking():
    import pymupdf

    from src.chunking.semantic_chunker import split_into_sentences
    from src.config import PROJECT_ROOT

    path = PROJECT_ROOT / "data" / "raw_pdfs" / "晶方科技：晶方科技2025年年度报告.pdf"
    with pymupdf.open(path) as pdf:
        text, tables, _ = PDFLoader()._extract_page_layout(pdf[6])
    sentences = split_into_sentences("\n\n".join([text, *tables]), 6, "晶方科技")
    rows = [sentence for sentence, is_table in sentences if is_table and "5,172,547,549.51" in sentence]
    assert len(rows) == 1
    assert "| 总资产 | 5,172,547,549.51 |" in rows[0]


def test_web_search_uses_the_single_pipeline_with_request_rewrite(monkeypatch):
    pytest.importorskip("gradio")
    from app import web_app

    class Pipeline:
        def search(self, question, *, use_rewrite):
            return question, use_rewrite

    pipeline = Pipeline()
    monkeypatch.setattr(web_app, "get_pipeline", lambda: pipeline)
    assert web_app._run_search("营业收入", False) == ("营业收入", False)


def test_only_chinese_text_reports_are_admitted_and_indexed(tmp_path, monkeypatch):
    import pymupdf
    import run_indexing
    from src.agent.tools import ReportCatalog
    from src.utils.helpers import compute_file_sha1

    pdfs = tmp_path / "年报"
    chunks = tmp_path / "切片"
    pdfs.mkdir()
    chunks.mkdir()
    contents = {
        "甲公司：2025年年度报告.PDF": ("本公司本年度营业收入及净利润详见合并财务报表。 " * 3, "china-s"),
        "乙公司：2025年年度报告.pdf": ("2025 2024 2023 123,456.78", "helv"),
        "丙公司：2025年年度报告.pdf": ("", "helv"),
    }
    digests = {}
    for name, (text, font) in contents.items():
        with pymupdf.open() as doc:
            page = doc.new_page()
            if text:
                page.insert_textbox((20, 20, 550, 330), text, fontname=font)
            doc.save(pdfs / name)
        digests[name] = compute_file_sha1(pdfs / name)

    chinese, numbers_only, blank = (pdfs / name for name in contents)
    check_report_pdf(chinese)
    for rejected in (numbers_only, blank):
        with pytest.raises(ValueError, match="以中文为主"):
            check_report_pdf(rejected)

    chinese_id = digests[chinese.name]
    assert set(PDFLoader(pdfs).process_and_save_all(tmp_path / "parsed")) == {chinese_id}
    assert set(ReportCatalog(pdfs).reports()) == {chinese_id}

    import json

    from run_chunking import cached_reports
    parsed = tmp_path / "parsed"
    cache = parsed / f"{chinese_id}.json"
    stale = parsed / ("d" * 40 + ".json")
    stale.write_text("过期文件，不应读取", encoding="utf-8")
    assert cached_reports(pdfs, parsed) == {chinese_id: cache}
    doc = json.loads(cache.read_text(encoding="utf-8"))
    doc["pages"] = [{"text": "2025 2024 2023"}]
    cache.write_text(json.dumps(doc), encoding="utf-8")
    assert cached_reports(pdfs, parsed) == {}

    monkeypatch.setattr(run_indexing, "DATA_DIR", pdfs)
    monkeypatch.setattr(run_indexing, "CHUNKS_DIR", chunks)
    for digest in [*digests.values(), "e" * 40]:
        for suffix, value in (
            ("children", [{"file_sha1": digest}]), ("parents", [{"file_sha1": digest}]), ("mapping", {}),
        ):
            (chunks / f"{digest}_{suffix}.json").write_text(json.dumps(value), encoding="utf-8")
    children, parents, _ = run_indexing.load_all_chunks()
    assert children == parents == [{"file_sha1": chinese_id}]


def test_web_cites_catalog_metadata_without_a_pdf_page():
    pytest.importorskip("gradio")
    from app.web_app import format_answer_markdown

    result = {
        "answer": "报告名 [1]",
        "references": [{
            "cited_index": 1, "pdf_sha1": "a" * 40, "file_name": "公司年报.pdf",
            "company": "公司", "page_index": None, "kind": "metadata",
        }],
    }
    formatted = format_answer_markdown(result)
    assert "报告元数据" in formatted
    assert "第 1 页" not in formatted
