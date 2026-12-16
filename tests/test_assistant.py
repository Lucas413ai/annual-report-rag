"""Service-level regressions. No credentials, Feishu connection or model needed."""
from concurrent.futures import ThreadPoolExecutor
import pytest

from src.agent.agent import ReActAgent
from src.agent.assistant import AnnualReportAssistant
from src.config import PROJECT_ROOT
from src.finance.store import FinanceStore
from tests.test_agent import ScriptedClient, SearchPipeline, answer, tool, snippet
from tests.test_finance_store import _pdf


@pytest.fixture(scope="module")
def assistant(tmp_path_factory):
    directory = PROJECT_ROOT / "data" / "raw_pdfs"
    store = FinanceStore(tmp_path_factory.mktemp("figures") / "facts.sqlite3")
    assert store.sync(directory)["facts"] == 198
    return AnnualReportAssistant(store=store, pdf_dir=directory)


def users(*questions):
    return [{"role": "user", "content": q} for q in questions]


def test_disambiguation_and_successive_years(assistant):
    for q in ["2024年的营收呢？", "晶方科技净利润是多少？"]:
        assert assistant.ask(q)["status"] == "clarification"
    h = users("晶方科技2025年营收", "上一年呢？")
    assert assistant.ask("再上一年呢？", h)["value"] == "913288878.20"
    assert assistant.ask("同比呢？", h)["value"] == "23.72"
    assert assistant.ask("晶方科技", users("2024年的营收？"))["value"] == "1129957381.01"
    assert assistant.ask("那它呢？", users("华明装备和晶方科技营收"))["status"] == "clarification"
    assert assistant.ask("它的总资产", users("晶方科技营收", "比亚迪呢"))["status"] == "clarification"


def test_followup_and_unit(assistant):
    h = users("晶方科技2025年度的营收")
    other = assistant.ask("跟横店影视比呢？", h)
    assert len(other["references"]) == 2
    assert "14.74 亿元" in assistant.ask("换成亿元", h)["answer"]
    h = [{"role": "user", "content": [{"type": "text", "text": "晶方科技2025年度的营收"}]}]
    assert assistant.ask("2024年呢？", h)["value"] == "1129957381.01"
    assert assistant.ask("查晶方科技2025年年报中2024年的营业收入")["value"] == "1129957381.01"
    assert assistant.ask("晶方科技2024年报中2024年的营业收入")["status"] == "insufficient_evidence"
    assert assistant.ask("晶方科技2024年的年报里营收是多少")["status"] == "insufficient_evidence"


def test_compare_then_followup_keeps_both_subjects(assistant):
    history = users("晶方科技2025年营收", "上一年呢", "和横店影视对比呢")
    result = assistant.ask("两家相差多少？", history)
    assert result["value"] == "841516588.18" and len(result["references"]) == 2
    assert assistant.ask("它的总资产是多少？", history)["status"] == "clarification"
    assert assistant.ask("晶方科技2025年营收同比增长了多少元")["value"] == "343929700.77"
    assert assistant.ask("晶方科技2025年营收与去年相比增幅如何")["value"] == "30.44"


@pytest.mark.parametrize("q", ["德明利2025年上半年营收", "比亚迪和德明利2025年营收", "净利率是多少？",
                               "晶方科技营业收入增长的原因", "晶方科技2025年营收是否超过10亿？",
                               "晶方科技2025年一季度营业收入", "横店影视和天顺股份2025年营业收入同比谁更高"])
def test_compound_and_unknown_entities_never_get_partial_totals(q, assistant):
    assert assistant.ask(q, users("德明利2025年营业收入"))["status"] != "answered"


def test_trace_and_signed_growth(assistant):
    a = assistant.ask("天顺股份2025年营收同比")
    assert a["value"] == "-25.69" and a["model_calls"] == 0
    assert len(a["references"]) == 1 and len(a["evidence"]) == 2
    assert a["calculations"][0]["evidence_ids"] == ["E1", "E2"]
    assert "基数非正" in assistant.ask("横店影视2025年归母净利润同比")["answer"]
    assert "摘要" in assistant.ask("威胜信息的营业收入")["answer"]
    assert "营业总收入" in assistant.ask("指南针的营收")["answer"]


def test_cache_refresh_and_changed_pdf(tmp_path):
    file = tmp_path / "样例股份：2025年年度报告.pdf"
    store = FinanceStore(tmp_path / "index.sqlite3")
    _pdf(file)
    store.sync(tmp_path)
    a = AnnualReportAssistant(store=store, pdf_dir=tmp_path)
    query = "样例股份2025年营业收入"
    assert a.ask(query)["value"] == "120.00"
    _pdf(file, amount=135)
    assert a.ask(query)["status"] != "answered"
    store.sync(tmp_path)
    assert a.ask(query)["value"] == "135.00"
    file.unlink()
    assert a.ask(query)["status"] != "answered"


def test_each_turn_gets_new_references(assistant):
    with ThreadPoolExecutor(max_workers=4) as pool:
        answers = list(pool.map(lambda company: assistant.ask("那总资产呢", users(company + "营收")),
                                ["德明利", "横店影视", "天顺股份", "晶方科技"] * 4))
    assert [a["references"][0]["company"] for a in answers] == ["德明利", "横店影视", "天顺股份", "晶方科技"] * 4
    answers[0]["references"].clear()
    assert assistant.ask("德明利的总资产")["references"]


def test_finance_tool_and_repair(assistant):
    client = ScriptedClient(
        [tool("a", "lookup_financials", company="晶方科技", year=2025, report_year=2025, metric="营业收入")],
        answer("1473887081.78", ["E9"]), answer("1473887081.78", ["E1"]), {"supported": True},
    )
    original = ReActAgent(SearchPipeline(), client=client, pdf_dir=assistant.finance.pdf_dir)
    service = AnnualReportAssistant(original, store=assistant.finance.store)
    r = service.ask("晶方科技2025年营收有何变化？")
    assert r["route"] == "react" and r["status"] == "answered"
    assert r["model_calls"] == 4 and r["rounds"] == 3
    assert original.financial_lookup is None
    assert any(t["function"]["name"] == "lookup_financials" for t in client.requests[0]["tools"])


def test_scope_cannot_be_overridden_by_tool_query():
    client = ScriptedClient([tool("a", "search_reports", query="错公司")], answer("120", ["E1"]))
    pipeline = SearchPipeline([snippet("营业收入120元", 0)])
    pipeline.evidence_in_scope = lambda query, refs: False
    result = ReActAgent(pipeline, client=client, verify=False).ask("正确公司营业收入")
    assert result["reason"] == "citation_out_of_scope"


def test_general_chat_and_help(assistant):
    assert assistant.ask("你好！")["model_calls"] == 0
    assert "晶方科技" in assistant.ask("有哪些公司？")["answer"]
    client = ScriptedClient("你今天过得怎么样？")
    service = AnnualReportAssistant(ReActAgent(SearchPipeline(), client=client), store=assistant.finance.store)
    r = service.ask("聊聊天吧")
    assert r["answer"] == "你今天过得怎么样？" and r["status"] == "chat"
    assert len(client.requests) == 1 and "tools" not in client.requests[0]
    assert "小研" in client.requests[0]["messages"][0]["content"]
    assert service.suggestions(r) == []


def test_performance_and_original_financial_rows(assistant):
    from app.feishu_cards import _display_excerpt, excerpts

    assert "11 家公司" in assistant.ask("你有哪几家公司？")["answer"]
    for company in assistant.finance.companies():
        result = assistant.ask(company + "业绩怎么样")
        assert result["status"] == "answered" and result["model_calls"] == 0
        assert len(result["calculations"]) == 3 and len(result["evidence"]) == 6
        assert "业绩概览" not in {o["label"] for o in assistant.suggestions(result)}
        quotes = excerpts(result, None)
        for ref in result["references"]:
            text = _display_excerpt(quotes[ref["cited_index"]], result, ref)
            assert "|" not in text
            for row in result["evidence"]:
                if ref["page_index"] in row["page_indexes"]:
                    assert row["amount"] in text.replace(",", "")
    summary = assistant.ask("晶方科技2025年业绩概览")
    quote = excerpts(summary, None)[1]
    assert quote.count("营业收入") == 1 and quote.count("单位：元") == 1
    assert "2024年 | 本期比上年同期增减(%) | 2023年" in quote
    assert "归属于上市公司股东的净利润" in quote and "1,473,887,081.78" in quote
    assert "30.44%" in summary["answer"] and "36.13%" in summary["answer"]
    assert "由亏转盈" in assistant.ask("横店影视业绩怎么样")["answer"]
    assert "经营现金净流出" in assistant.ask("德明利2025年业绩概览")["answer"]
    assert "亏损收窄" in assistant.ask("龙大美食业绩概览")["answer"]
    assert assistant.ask("晶方科技上半年业绩怎么样")["status"] != "answered"
    assert assistant.ask("晶方科技和未收录公司业绩怎么样")["status"] != "answered"


def test_card_suggestions_preserve_comparison_year_and_context(assistant):
    h = users("晶方科技2025年营收", "上一年呢", "和横店影视对比呢")
    clarification = assistant.ask("它的总资产呢", h)
    assert [o["query"] for o in assistant.suggestions(clarification)] == [
        "晶方科技2024年总资产", "横店影视2024年总资产"]
    overview = assistant.ask("它的业绩怎么样", users("晶方科技2025年营收"))
    previous = assistant.ask("上一年呢", users(overview["history_question"]))
    assert previous["history_question"] == "晶方科技2024年业绩概览"
    assert previous["value"][0] == "1129957381.01"
    clarify = assistant.ask("净利润呢", users(previous["history_question"]))
    assert assistant.suggestions(clarify)[0]["query"] == "晶方科技2024年归母净利润"
    result = assistant.ask("晶方科技2025年营收")
    follow = assistant.suggestions(result)[0]
    assert follow["label"] == "看同比" and assistant.ask(follow["query"])["value"] == "30.44"


def test_consolidated_statement_choice_cites_verified_total(assistant):
    from app.feishu_cards import excerpts

    clarify = assistant.ask("晶方科技2025年净利润")
    actions = {o["label"]: o["query"] for o in assistant.suggestions(clarify)}
    total = assistant.ask(actions["合并净利润"])
    assert total["value"] == "369272901.05" and total["model_calls"] == 0
    assert total["references"][0]["page_index"] == 77
    assert "369,272,901.05" in excerpts(total, None)[1]
    assert assistant.ask(actions["归母净利润"])["value"] == "369617694.92"
    assert assistant.ask(actions["扣非净利润"])["value"] == "328237804.93"
    assert assistant.ask("晶方科技2025年合并净利润同比")["value"] == "45.99"
    assert assistant.ask("陕国投Ａ2025年合并净利润")["references"][0]["page_index"] == 97
    assert assistant.ask("龙大美食2023年合并净利润")["value"] == "-1507057139.80"
    assert assistant.ask("晶方科技2024年报中的合并净利润")["status"] != "answered"
    missing = assistant.ask("威胜信息2025年合并净利润")
    assert missing["status"] == "insufficient_evidence" and "摘要" in missing["answer"]
    assert all(o["label"] != "合并净利润" for o in assistant.suggestions(assistant.ask("威胜信息净利润")))


def test_consolidated_statement_rejects_ambiguous_or_mismatched_rows():
    from src.finance.consolidated import _verify

    header = "合并利润表单位:元项目2025年度2024年度一、营业总收入"
    line = "五、净利润30.0010.00(二)按所有权归属分类1.归属于母公司股东的净利润28.009.002.少数股东损益2.001.00六、其他综合收益"
    assert _verify([header, line], 2025)[0] == 1
    assert _verify([header.replace("合并", "母公司"), line], 2025) is None
    assert _verify([header.replace("单位:元", "单位:万元"), line], 2025) is None
    assert _verify([header, line.replace("28.00", "27.00")], 2025) is None
    assert _verify([header, line], 2024) is None


def test_trend_buttons_and_explicit_dates(assistant):
    for q in ["晶方科技近三年营收趋势", "晶方科技2023年至2025年营业收入", "晶方科技2023—2025年营收走势"]:
        r = assistant.ask(q)
        assert r["operation"] == "trend" and r["model_calls"] == 0
        assert r["value"] == ["913288878.20", "1129957381.01", "1473887081.78"]
        assert "连续两年上升" in r["answer"] and "+23.72%" in r["answer"] and "+30.44%" in r["answer"]
        assert len(r["references"]) == 1 and len(r["calculations"]) == 2
        assert r["calculations"][0]["evidence_ids"] == ["E3", "E2"]
        assert r["calculations"][1]["evidence_ids"] == ["E2", "E1"]
    options = assistant.suggestions(assistant.ask("晶方科技2025年营收"))
    trend = next(o["query"] for o in options if o["label"] == "三年趋势")
    assert assistant.ask(trend)["value"] == r["value"]
    switched = assistant.ask("横店影视呢", users(r["history_question"]))
    assert "先降后升" in switched["answer"] and switched["operation"] == "trend"
    loss = assistant.ask("横店影视近三年归母净利润")
    assert "扭亏为盈" in loss["answer"] and "2.56 亿元" in loss["answer"]
    assert assistant.ask("晶方科技2024年近三年营收趋势")["status"] == "insufficient_evidence"
    for q in ["晶方科技近三年上半年营收", "晶方科技近三年营收复合增长率", "晶方科技和其他企业近三年营收"]:
        assert assistant.ask(q)["status"] != "answered"


def test_margin_comparison_and_ambiguity(assistant):
    r = assistant.ask("晶方科技和横店影视谁的盈利能力更好")
    assert r["value"] == ["25.08", "6.93"] and "18.15 个百分点" in r["answer"]
    assert "归母净利润 ÷ 营业收入" in r["answer"] and r["model_calls"] == 0
    assert len(r["calculations"]) == 3 and len(r["references"]) == 2
    assert len(r["calculations"][2]["evidence_ids"]) == 4
    assert assistant.ask("上一年呢", users(r["history_question"]))["value"] == ["22.37", "-4.89"]
    h = users("晶方科技2025年营收", "上一年呢", "和横店影视对比呢")
    choices = assistant.suggestions(assistant.ask("净利率呢", h))
    assert len(choices) == 3 and all("晶方科技和横店影视2024年" in o["query"] for o in choices)
    assert assistant.ask(choices[0]["query"])["value"] == ["22.37", "-4.89"]
    assert assistant.ask(choices[2]["query"])["value"] == ["22.39", "-4.89"]
    assert assistant.ask("威胜信息合并净利率")["reason"] == "summary_only"
    assert "不作排名" in assistant.ask("晶方科技和指南针归母净利率")["answer"]
    assert assistant.ask("晶方科技和未收录公司归母净利率")["status"] != "answered"
    assert assistant.ask("谁的盈利能力更好", users("晶方科技2025年营收"))["status"] == "clarification"


def test_missing_year_and_no_silent_substitution(assistant):
    missing = assistant.ask("晶方科技和龙大美食2025年营收对比")
    ambiguous = assistant.ask("晶方科技和龙大美食营收对比")
    assert missing["status"] == "insufficient_evidence" and not missing["references"]
    assert ambiguous["status"] == "clarification"
    for r in (missing, ambiguous):
        options = assistant.suggestions(r)
        assert [o["query"] for o in options] == ["晶方科技和龙大美食2024年营业收入", "晶方科技和龙大美食2023年营业收入"]
        assert all(assistant.ask(o["query"])["status"] == "answered" for o in options)
    rejected = assistant.ask("晶方科技2024年报中的营收")
    assert "未收录" in rejected["answer"] and rejected["status"] == "insufficient_evidence"
    assert assistant.ask("晶方科技2024年的营收")["status"] == "answered"


def test_why_followup_requires_one_known_subject(assistant):
    from src.agent.follow_ups import analysis_follow_up
    companies = assistant.finance.companies()
    earlier = users("晶方科技2025年营业收入")
    prompt = analysis_follow_up("为什么增长？", earlier, companies)
    assert prompt.startswith("晶方科技2025年营业收入") and "不推测" in prompt
    assert "归母净利润" in analysis_follow_up("它为什么扭亏为盈？", users("横店影视2025年业绩概览"), companies)
    assert "晶方科技2025年" in analysis_follow_up("看看风险", earlier, companies)
    assert analysis_follow_up("为什么", users("晶方科技和横店影视营收"), companies) is None
    assert analysis_follow_up("为什么", users("晶方科技营收", "另一家未收录的公司"), companies) is None
    assert analysis_follow_up("为什么另一家公司增长", earlier, companies) is None


def test_choices_keep_profit_question_instead_of_switching_metrics(assistant):
    def options(query):
        result = assistant.ask(query)
        assert result["status"] == "clarification"
        return [o["query"] for o in assistant.suggestions(result)]

    comparison = options("晶方科技和横店影视哪个更赚钱")
    assert comparison == ["晶方科技和横店影视2025年归母净利润", "晶方科技和横店影视2025年归母净利率"]
    profit = options("晶方科技和横店影视净利润对比")
    assert len(profit) == 3 and all("净利润" in q and "晶方科技和横店影视" in q for q in profit)
    assert all("同比" in q for q in options("晶方科技净利润同比"))
    trend = options("晶方科技近三年净利润")
    assert len(trend) == 2 and all(assistant.ask(q)["operation"] == "trend" for q in trend)
    assert all("2024年" in q for q in options("晶方科技和龙大美食净利率对比"))
    assert assistant.ask("晶方科技2024年报中净利率")["status"] == "insufficient_evidence"


def test_all_finance_choices_in_sample_reports_remain_answerable(assistant):
    for c in assistant.finance.companies():
        for topic in ("营业收入", "净利润", "业绩概览", "归母净利率", "净利率", "归母净利润同比", "近三年营收趋势",
                      "近三年净利润", "净利润同比", "合并净利率", "营业收入同比", "近三年经营现金流净额"):
            result = assistant.ask(c + topic)
            for choice in assistant.suggestions(result):
                query = choice["query"]
                if "风险" in query or "解释" in query:
                    continue  # Requires the live evidence agent.
                follow = assistant.ask(query)
                assert follow["status"] in ("answered", "chat"), (c, topic, query)
                if follow["status"] == "answered":
                    assert follow["references"] and all(r["company"] == c for r in follow["references"])
