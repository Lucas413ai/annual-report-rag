"""End-to-end local conversations with the included annual reports and the Feishu SDK."""
import json
from itertools import combinations
from types import SimpleNamespace

import pytest

from app.feishu_bot import FeishuBot, _content, message_replier
from app.feishu_cards import build_card, excerpts
from src.agent.assistant import AnnualReportAssistant
from src.config import PROJECT_ROOT
from src.finance.store import FinanceStore
from tests.test_feishu_bot import _fake_client, _question


@pytest.fixture(scope="module")
def assistant(tmp_path_factory):
    folder = PROJECT_ROOT / "data" / "raw_pdfs"
    store = FinanceStore(tmp_path_factory.mktemp("dialogue") / "finance.sqlite3")
    store.sync(folder)
    return AnnualReportAssistant(store=store, pdf_dir=folder)


def turns(assistant, *questions):
    history = []
    for question in questions:
        r = assistant.ask(question, history)
        yield r
        history.extend([{"role": "user", "content": r.get("history_question", question)},
                        {"role": "assistant", "content": r["answer"]}])


def test_guided_navigation_and_summary_filter(assistant):
    home = assistant.ask("菜单")
    assert home["model_calls"] == 0
    assert [x["label"] for x in assistant.suggestions(home)] == ["看公司业绩", "对比两家", "深度解读", "读经营风险"]
    catalog = assistant.ask("查看支持的公司")
    choices = assistant.suggestions(catalog)
    assert len(choices) == 11 and all(assistant.ask(o["query"])["status"] == "answered" for o in choices)
    for q in ["选择公司做解读", "读经营风险"]:
        names = {o["label"] for o in assistant.suggestions(assistant.ask(q))}
        assert len(names) == 10 and "威胜信息" not in names
    assert assistant.ask("威胜信息2025年深度解读")["reason"] == "no_full_report"
    assert assistant.ask("晶方科技2024年深度解读")["reason"] == "no_full_report"
    assert assistant.ask("晶方科技最近一年业绩怎么样")["operation"] == "overview"
    assert assistant.ask("晶方科技")["operation"] == "overview"


def test_persona_followups_use_verified_figures_and_keep_scope(assistant):
    home = assistant.ask("小研，你是谁？")
    assert "小研" in home["answer"] and len(assistant.suggestions(home)) == 4
    thanks = assistant.ask("谢谢啦")
    assert thanks["plain_reply"] and not assistant.suggestions(thanks)
    result = list(turns(assistant, "小研，晶方科技2025年营收", "谢谢", "上一年呢",
                        "不是2024年，是2025年", "同比呢", "说人话", "怎么算的", "换成横店影视"))
    assert [result[i]["evidence"][0]["year"] for i in (0, 2, 3)] == [2025, 2024, 2025]
    assert all(r["model_calls"] == 0 for r in result)
    assert all(s in result[5]["answer"] for s in ("30.44%", "11.30 亿元", "14.74 亿元"))
    assert "1129957381.01" in result[6]["answer"] and "30.44%" in result[6]["answer"]
    assert result[-1]["operation"] == "yoy" and {e["company"] for e in result[-1]["evidence"]} == {"横店影视"}


def test_explanations_never_accept_numbers_from_history(assistant):
    history = [{"role": "user", "content": "晶方科技2025年归母净利率"},
               {"role": "assistant", "content": "错误口径 99.99%，第999页"}]
    r = assistant.ask("通俗一点", history)
    assert "每 100 元" in r["answer"] and "25.08 元" in r["answer"]
    assert "99.99" not in r["answer"] and r["references"][0]["page_index"] == 5
    assert assistant.ask("怎么算的")["status"] == "clarification"
    assert not assistant.ask("我说的是未入库股份", history)["references"]
    assert assistant.ask("经营现金流呢", history)["requested_metrics"] == ["经营现金流净额"]


def test_feishu_courtesy_and_style_preserve_original_evidence(assistant):
    pytest.importorskip("lark_oapi")
    sent, calls = [], []

    def api(request):
        sent.append(request.body)
        return SimpleNamespace(success=lambda: True)

    def ask(q, history):
        calls.append(q)
        return assistant.ask(q, history)

    bot = FeishuBot(ask, message_replier(_fake_client(api)), lambda _: None, max_query_chars=2000,
                    suggest=assistant.suggestions, progress_delay=30)

    def send(q):
        bot.receive(_question(f"om_{len(sent)}", q))
        bot.process_one()
        return sent[-1].content

    assert "30.44%" in send("小研，晶方科技2025年营收同比")
    assert "不客气" in send("谢谢") and sent[-1].msg_type == "text"
    assert "11.30 亿元" in send("说人话")
    assert "本期" in send("怎么算的")
    assert "PDF 第 6 页" in send("你确定吗")
    assert "1,473,887,081.78" in send("小研，原文呢")
    assert "猜你想问" in send("一句话总结")
    assert "1,129,957,381.01" in send("完整回答")
    assert calls == ["小研，晶方科技2025年营收同比", "谢谢"]
    assert "2024 年" in send("上一年呢")
    send("/reset")
    assert "1,129,957,381.01" not in send("怎么算的")


def test_two_companies_split_across_turns(assistant):
    a, b, pair, prev, former = list(turns(assistant, "晶方科技怎么样", "横店影视呢", "这两家对比一下", "上一年呢", "前者呢"))
    assert a["operation"] == b["operation"] == former["operation"] == "overview"
    assert pair["operation"] == prev["operation"] == "compare"
    assert all(row["year"] == 2024 for row in prev["evidence"])
    assert former["history_question"] == "晶方科技2024年业绩概览"
    assert pair["presentation"]["rows"][3] == ["归母净利率", "25.08%", "6.93%"]
    assert "横店影视营收更高" in pair["answer"] and "晶方科技归母净利润更高" in pair["answer"]
    assert len(pair["evidence"]) == 6 and len(pair["references"]) == 2 and len(pair["calculations"]) == 2
    assert [x["evidence_ids"] for x in pair["calculations"]] == [["E2", "E1"], ["E5", "E4"]]
    _, _, choice = list(turns(assistant, "晶方科技近三年营收趋势", "横店影视呢", "这两家公司哪个更赚钱？"))
    assert [o["query"] for o in assistant.suggestions(choice)] == [
        "晶方科技和横店影视2025年归母净利润", "晶方科技和横店影视2025年归母净利率"]
    _, _, unknown = list(turns(assistant, "晶方科技怎么样", "未收录的公司呢", "这两家对比一下"))
    assert unknown["status"] != "answered"
    _, risk = list(turns(assistant, "晶方科技和横店影视业绩对比", "风险呢"))
    assert [o["label"] for o in assistant.suggestions(risk)] == ["晶方科技", "横店影视"]
    assert all("2025年" in o["query"] and "风险" in o["query"] for o in assistant.suggestions(risk))


def test_comparison_respects_scope_and_common_years(assistant):
    diff = assistant.ask("对比晶方科技和龙大美食")
    assert diff["status"] == "clarification"
    assert [o["query"] for o in assistant.suggestions(diff)] == [
        "晶方科技和龙大美食2024年业绩对比", "晶方科技和龙大美食2023年业绩对比"]
    result = assistant.ask("晶方科技和指南针业绩对比")
    assert "口径不同" in result["answer"] and "营收更高" not in result["answer"]
    assert assistant.ask("晶方科技和横店影视2025年上半年业绩对比")["status"] != "answered"
    assert assistant.ask("晶方科技和横店影视与未收录企业的业绩对比")["status"] != "answered"
    scoped = list(turns(assistant, "晶方科技2025年营收", "上一年呢", "和横店影视对比呢"))[-1]
    assert scoped["requested_metrics"] == ["营业收入"] and len(scoped["evidence"]) == 2


def test_all_sample_company_pairs_and_followup_buttons(assistant):
    for first, second in combinations(assistant.finance.companies(), 2):
        result = assistant.ask(f"{first}和{second}业绩对比")
        if result["status"] == "clarification":
            assert result["reason"] == "different_editions"
            result = assistant.ask(assistant.suggestions(result)[0]["query"])
        assert result["operation"] == "compare" and len(result["calculations"]) == 2
        assert {r["company"] for r in result["evidence"]} == {first, second}
        assert len({r["year"] for r in result["evidence"]}) == 1
        options = assistant.suggestions(result)
        assert len(options) == 3
        for option in options:
            follow = assistant.ask(option["query"])
            assert follow["status"] == "answered" and {r["company"] for r in follow["references"]} == {first, second}
        card = build_card(result, *_content(result, lambda _: None), excerpts(result, None), options, "demo")
        assert len(json.dumps(card, ensure_ascii=False).encode("utf-8")) < 26_000


def test_tickers_match_original_page_and_keep_leading_zeros(assistant):
    for company in assistant.finance.companies():
        r = assistant.ask(f"{company}的股票代码是多少")
        assert r["route"] == "ticker" and len(r["value"]) == 6
        assert r["value"] in excerpts(r, None)[1] and r["references"][0]["company"] == company
        assert assistant.ask(r["value"] + "的营业收入")["value"] == assistant.ask(company + "营收")["value"]
    assert assistant.ask("001309是哪家公司")["value"] == "001309"
    assert assistant.ask("603005 2025年营收")["value"] == "1473887081.78"
    assert assistant.ask("对比603005和603103")["operation"] == "compare"
    assert assistant.ask("603005和999999的营收")["reason"] == "unverified_ticker"
    assert assistant.ask("晶方科技2025年营收大于603005元吗")["status"] != "answered"


def test_briefing_headline_and_fallback(assistant):
    fact = assistant.ask("德明利2025年业绩概览")
    text = "主业变化：年报数据。\n利润与现金：公司经营现金净流出。\n值得跟踪：观察后续回款。"
    recovered = dict(status="answered", answer=text, evidence=fact["evidence"], references=fact["references"] + [
        dict(fact["references"][0], kind="page", page_index=33, cited_index=2)])
    responses = iter([recovered, dict(recovered, answer="量价齐升"),
                      dict(recovered, references=assistant.ask("晶方科技营收")["references"])])
    fake = SimpleNamespace(ask=lambda *_: next(responses))
    service = AnnualReportAssistant(fake, store=assistant.finance.store, pdf_dir=assistant.finance.pdf_dir)
    r = service.ask("帮我分析一下德明利")
    assert r["operation"] == "briefing" and r["answer"].startswith("营收 107.89 亿元")
    assert "经营现金流 -22.41 亿元" in r["answer"]
    for _ in range(2):
        r = service.ask("德明利2025年深度解读")
        assert r["operation"] == "overview" and r["briefing_fallback"]
        assert "没能核实" in r["answer"] and "量价齐升" not in r["answer"]


def test_menu_buttons_typed_selection_and_source_panel(assistant):
    pytest.importorskip("lark_oapi")
    requests = []

    def api(request):
        requests.append(request)
        return SimpleNamespace(success=lambda: True)

    bot = FeishuBot(assistant.ask, message_replier(_fake_client(api)), lambda _: None, max_query_chars=2000,
                    suggest=assistant.suggestions, progress_delay=30)

    def send(text):
        n = len(requests)
        bot.receive(_question(f"om_{n}", text))
        bot.process_one()
        assert len(requests) == n + 1
        request = requests[-1]
        assert request.body.msg_type == "interactive" and len(request.body.content.encode()) < 26000
        return json.loads(request.body.content)

    send("菜单")
    first = send("2")
    buttons = [col["elements"][0] for row in first["body"]["elements"] if row["tag"] == "column_set"
               for col in row["columns"]]
    assert len(buttons) == 11 and buttons[10]["behaviors"][0]["value"]["choice"] == 11
    assert "晶方科技" in send("晶方科技")["header"]["title"]["content"]
    compare = send("横店影视")
    assert "企业对比" in compare["header"]["title"]["content"]
    panels = [row for row in compare["body"]["elements"] if row["tag"] == "collapsible_panel"]
    assert len(panels) == 1 and panels[0]["expanded"] is False
    assert "横店影视" in json.dumps(panels[0], ensure_ascii=False)
    original = send("原文呢")
    assert all(row["tag"] != "collapsible_panel" for row in original["body"]["elements"])
    assert "2024 年" in send("上一年呢")["config"]["summary"]["content"]
    send("有哪些公司")
    assert "龙大美食" in send("11")["header"]["title"]["content"]
