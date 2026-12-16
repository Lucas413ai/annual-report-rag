"""Offline regressions for the ReAct loop, evidence and document tools."""

from __future__ import annotations

import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from src.agent import ReActAgent
from src.agent.tools import InvalidToolArguments, calculate


REPORT_A = "a" * 40
REPORT_B = "b" * 40


def snippet(text, page, report_id=REPORT_A, company="示例公司"):
    return {
        "file_sha1": report_id, "company": company, "text": text, "page_nums": [page],
    }


def tool(tool_id, name, **arguments):
    return SimpleNamespace(
        id=tool_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
    )


def answer(value, evidence_ids, calculation_ids=()):
    return {
        "status": "answered", "answer": str(value), "value": value,
        "evidence_ids": evidence_ids, "calculation_ids": list(calculation_ids),
    }


class ScriptedClient:
    base_url = "https://api.deepseek.com"

    def __init__(self, *replies):
        self.pending = iter(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        reply = next(self.pending)
        if isinstance(reply, Exception):
            raise reply
        calls = reply if isinstance(reply, list) else None
        content = None if calls else (json.dumps(reply, ensure_ascii=False) if isinstance(reply, dict) else reply)
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="tool_calls" if calls else "stop",
                message=SimpleNamespace(
                    content=content, tool_calls=calls, reasoning_content="private model text",
                ),
            )],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5, total_tokens=25),
        )


class SearchPipeline:
    lang = "zh"
    index_dir = None

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.queries = []

    def search(self, query):
        self.queries.append(("full", query))
        return {"parent_contexts": next(self.responses)}

    def search_simple(self, query):
        self.queries.append(("simple", query))
        return {"parent_contexts": next(self.responses)}


class ReActTests(unittest.TestCase):
    def test_comparison_rejects_a_missing_company_page_even_without_model_verification(self):
        pipeline = SearchPipeline([
            snippet("营业收入为120元", 4),
            snippet("营业收入为100元", 9, REPORT_B, "第二公司"),
        ])
        pipeline.comparison_companies = lambda query: ["示例公司", "第二公司"]
        scripted_model = ScriptedClient(
            [tool("compare", "search_reports", query="比较两家公司营业收入")],
            answer("示例公司", ["E1"]),
        )
        result = ReActAgent(pipeline, client=scripted_model, verify=False).ask("哪家营业收入更高？")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["reason"], "incomplete_comparison_evidence")
        self.assertEqual(result["references"], [])

    def test_comparison_rejects_a_citation_from_the_wrong_report_year(self):
        pipeline = SearchPipeline([
            snippet("本期营业收入为120元", 4),
            snippet("本期营业收入为100元", 9, REPORT_B, "第二公司"),
            snippet("指定年报营业收入为100元", 11, "c" * 40, "第二公司"),
        ])
        pipeline.comparison_companies = lambda query: ["示例公司", "第二公司"]
        pipeline.comparison_report_ids = lambda query: frozenset({REPORT_A, "c" * 40})
        scripted_model = ScriptedClient(
            [tool("compare", "search_reports", query="比较两家公司营业收入")],
            answer("示例公司", ["E1", "E2", "E3"]),
        )
        result = ReActAgent(pipeline, client=scripted_model, verify=False).ask("哪家2025年报的营业收入更高？")
        self.assertEqual(result["reason"], "incomplete_comparison_evidence")
        self.assertEqual(result["references"], [])

    def test_multi_step_arithmetic_and_verification(self):
        pipeline = SearchPipeline(
            [snippet("2024年营业收入为 120.0 亿元", 8)],
            [snippet("2023年营业收入为 100 亿元", 9, REPORT_B)],
        )
        client = ScriptedClient(
            [tool("one", "search_reports", query="示例公司 2024 年营业收入")],
            [tool("two", "search_reports", query="示例公司 2023 年营业收入")],
            [tool("three", "calculate", expression="(120.0-100)/100*100", evidence_ids=["E1", "E2"])],
            answer("20%", ["E1", "E2"], ["C1"]),
            {"supported": True},
        )
        agent = ReActAgent(pipeline, client=client)
        result = agent.ask("那同比增长多少？", history=[
            {"role": "user", "content": "示例公司 2024 年营业收入是多少？"},
            {"role": "assistant", "content": "120 亿元 [1]"},
            {"role": "system", "content": "not conversation context"},
        ])
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["answer"], "20% [1][2]")
        self.assertEqual(result["value"], "20%")
        self.assertEqual([ref["page_index"] for ref in result["references"]], [8, 9])
        self.assertEqual([ref["pdf_sha1"] for ref in result["references"]], [REPORT_A, REPORT_B])
        self.assertEqual(result["rounds"], 4)
        self.assertEqual(result["model_calls"], 5)
        self.assertEqual(result["usage"], {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125})
        self.assertEqual(result["calculations"][0]["result"], "20")
        self.assertEqual(result["trace"][-1]["tool"], "verify_answer")
        self.assertEqual(result["trace"][-1]["status"], "ok")
        history = json.loads(client.requests[0]["messages"][1]["content"])["history"]
        self.assertEqual([row["role"] for row in history], ["user", "assistant"])
        self.assertEqual(client.requests[0]["extra_body"], {"thinking": {"type": "disabled"}})
        for request in client.requests:
            self.assertNotIn("private model text", str(request))
        observations = client.requests[2]["messages"]
        self.assertEqual([row["tool_call_id"] for row in observations if row["role"] == "tool"], ["one", "two"])

    def test_force_final_at_round_limit_and_use_simple_search(self):
        pipeline = SearchPipeline([snippet("报告期董事长是王某", 5)])
        client = ScriptedClient(
            [tool("one", "search_reports", query="示例公司 董事长")],
            answer("王某", ["E1"]),
        )
        result = ReActAgent(pipeline, client=client, max_rounds=1, verify=False, use_rewrite=False).ask("董事长是谁？")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(pipeline.queries, [("simple", "示例公司 董事长")])
        self.assertEqual(result["rounds"], 1)
        self.assertEqual(result["model_calls"], 2)
        self.assertEqual(client.requests[-1]["tool_choice"], "none")

    def test_duplicate_tool_request_reuses_evidence(self):
        pipeline = SearchPipeline([snippet("数据为 300 万元", 0)])
        client = ScriptedClient(
            [tool("one", "search_reports", query="总额"), tool("two", "search_reports", query="总额")],
            answer("300 万元", ["E1"]),
        )
        result = ReActAgent(pipeline, client=client, verify=False).ask("总额多少？")
        self.assertEqual(pipeline.queries, [("full", "总额")])
        self.assertEqual([row["status"] for row in result["trace"]], ["ok", "duplicate"])
        self.assertEqual(result["trace"][1]["evidence_ids"], ["E1"])

    def test_cannot_cite_other_turns_or_unretrieved_evidence(self):
        pipeline = SearchPipeline([snippet("报告期金额 50 元", 2)])
        client = ScriptedClient(
            [tool("one", "search_reports", query="金额")],
            answer("50 元", ["E1"]),
            answer("99", ["E1"]),
        )
        agent = ReActAgent(pipeline, client=client, verify=False)
        self.assertEqual(agent.ask("金额多少？")["status"], "answered")
        result = agent.ask("另一个金额多少？")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["reason"], "invalid_citation")
        self.assertEqual(result["references"], [])
        self.assertEqual(result["answer"], "N/A")

    def test_unverified_and_unavailable_answers(self):
        for final, status, reason in [
            ({"supported": False}, "insufficient_evidence", "verification_rejected"),
            (RuntimeError("provider connection failure"), "error", "model_unavailable"),
        ]:
            with self.subTest(status=status):
                pipeline = SearchPipeline([snippet("营业收入 1 万元", 2)])
                client = ScriptedClient(
                    [tool("one", "search_reports", query="营业收入")],
                    answer("营业收入为 10 万元", ["E1"]),
                    final,
                )
                result = ReActAgent(pipeline, client=client).ask("营业收入是多少？")
                self.assertEqual(result["status"], status)
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["answer"], "N/A")

    def test_calculation_rejects_unobserved_amount_and_code(self):
        self.assertEqual(calculate("(.3 - .2) / .2 * 100", [".3 元和 .2 元"]), "50")
        self.assertEqual(calculate("1.0023e3-1000", ["金额 1,002.30"]), "2.3")
        for expression in ["(999-100)/100", "__import__('os')", "10**10", "4/0", "1e-30*1e-30"]:
            with self.subTest(expression=expression):
                with self.assertRaises(InvalidToolArguments):
                    calculate(expression, ["100 亿元"])

    def test_provider_tool_schema_does_not_accept_paths(self):
        client = ScriptedClient(
            [tool("one", "read_report_page", report_id="../local-file.pdf", page_index=0)],
            {"status": "insufficient_evidence"},
        )
        result = ReActAgent(SearchPipeline(), client=client).ask("读取任意路径")
        self.assertEqual(result["trace"][0]["status"], "invalid")
        self.assertEqual(result["status"], "insufficient_evidence")

    def test_metadata_reference_has_no_pdf_page(self):
        data_dir = Path(__file__).resolve().parents[1] / "data" / "raw_pdfs"
        client = ScriptedClient(
            [tool("one", "lookup_reports", query="华明装备")],
            answer("华明装备", ["E1"]),
        )
        result = ReActAgent(SearchPipeline(), client=client, pdf_dir=data_dir, verify=False).ask(
            "当前语料内有哪些华明装备的年报？"
        )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["value"], "华明装备")
        self.assertEqual(result["references"][0]["kind"], "metadata")
        self.assertIsNone(result["references"][0]["page_index"])
        self.assertEqual(result["evidence"][0]["page_indexes"], [])

    @unittest.skipUnless(find_spec("fitz"), "PyMuPDF is required for original PDF pages.")
    def test_metadata_and_original_pdf_page(self):
        import fitz

        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "示例公司：2024年年度报告.pdf"
            with fitz.open() as pdf:
                page = pdf.new_page()
                page.insert_text(
                    (72, 72), "示例公司二零二四年度报告。本页为中文文本提取测试示例。",
                    fontname="china-s",
                )
                page = pdf.new_page()
                page.insert_text((72, 72), "合并营业收入 1,400,000 元", fontname="china-s")
                pdf.save(pdf_path)
            report_id = hashlib.sha1(pdf_path.read_bytes()).hexdigest()

            client = ScriptedClient(
                [tool("one", "lookup_reports", query="示例公司 2024")],
                [tool("two", "read_report_page", report_id=report_id, page_index=1)],
                answer("1,400,000 元", ["E2"]),
            )
            result = ReActAgent(SearchPipeline(), client=client, pdf_dir=directory, verify=False).ask("营业收入？")
            self.assertEqual(result["status"], "answered")
            self.assertEqual(result["references"][0]["file_name"], pdf_path.name)
            self.assertEqual(result["references"][0]["page_index"], 1)
            self.assertEqual(result["references"][0]["kind"], "page")
            self.assertIn("合并营业收入", result["evidence"][0]["text"])


if __name__ == "__main__":
    unittest.main()
