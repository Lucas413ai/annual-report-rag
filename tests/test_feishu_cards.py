"""Offline checks with real Feishu SDK objects and fake network calls."""
import json
from types import SimpleNamespace

import pytest

from app.feishu_bot import FeishuBot, message_replier
from app.feishu_cards import Choices, build_card, excerpts
from app.feishu_inbox import Question
from tests.test_feishu_bot import _fake_client, _question


def _result(query):
    return {"query": query, "route": "finance", "status": "answered", "answer": "结论 " + query + " [1]",
            "references": [{"company": "例企", "pdf_sha1": "doc", "page_index": 1, "cited_index": 1,
                            "file_name": "例企 2025.pdf"}],
            "evidence": [{"kind": "financial", "company": "例企", "pdf_sha1": "doc",
                          "page_indexes": [1], "metric": "营业收入", "text": "模型不可引用的说明",
                          "original_row": "单位：元；2025年 | 2024年\n营业收入 | 1,024.00 | 900.00"}]}


def _bot(reject=()):
    sdk = pytest.importorskip("lark_oapi")
    sent, calls = [], []

    def api(request):
        sent.append(request)
        return SimpleNamespace(success=lambda: request.body.msg_type not in reject, code=230099)

    def ask(query, history):
        calls.append((query, history))
        return _result(query)

    reply = message_replier(_fake_client(api))
    bot = FeishuBot(ask, reply, lambda _: None, max_query_chars=200, progress_delay=30,
                    suggest=lambda r: [{"label": "看同比", "query": r["query"] + "同比"}])
    dispatcher = (sdk.EventDispatcherHandler.builder("", "")
                  .register_p2_card_action_trigger(bot.card_action).build())

    def click(value, event_id="e1", user="ou_one", tenant="tenant", chat="oc_one"):
        event = {"schema": "2.0", "header": {"event_id": event_id, "event_type": "card.action.trigger",
                                            "tenant_key": tenant},
                 "event": {"operator": {"tenant_key": tenant, "open_id": user},
                           "context": {"open_chat_id": chat, "open_message_id": "om_card"},
                           "action": {"tag": "button", "value": value}}}
        return dispatcher._do_without_validation(json.dumps(event).encode("utf-8"))

    return bot, sent, calls, click


def test_sdk_click_uses_original_scope_and_queues_once():
    bot, sent, calls, click = _bot()
    for mid, q in [("om_first", "例企2025年营收"), ("om_next", "另一家2024年营收")]:
        bot.receive(_question(mid, q))
        bot.process_one()
    card = json.loads(sent[0].body.content)
    assert sent[0].body.msg_type == "interactive" and card["schema"] == "2.0"
    assert "年报原文" in sent[0].body.content and "PDF 第 2 页" in sent[0].body.content
    assert "1,024.00" in sent[0].body.content and "模型不可引用" not in sent[0].body.content
    button = card["body"]["elements"][-1]["columns"][0]["elements"][0]
    value = button["behaviors"][0]["value"]
    assert set(value) == {"ticket", "choice"}
    for change in [{"user": "ou_other"}, {"chat": "oc_other"}, {"tenant": "another"}]:
        assert "已过期" in click(value, **change).toast.content
    for bad in [{}, {"choice": 1}, {**value, "choice": 0}, {**value, "choice": True},
                {**value, "ticket": "bad"}, {**value, "choice": 2}]:
        click(bad)
    assert bot.inbox.empty()
    assert "正在查询" in click({**value, "query": "篡改的指令"}).toast.content
    click(value)
    assert len(calls) == 2 and bot.inbox.qsize() == 1 and len(sent) == 2
    bot.process_one()
    assert calls[-1] == ("例企2025年营收同比", [])
    assert sent[-1].paths["message_id"] == "om_first"
    assert sent[-1].body.uuid != sent[0].body.uuid
    click(value)
    assert bot.inbox.empty()
    bot.receive(_question("om_clear", "/reset"))
    bot.process_one()
    assert "已过期" in click(value, event_id="e2").toast.content
    assert bot.inbox.empty()


def test_callback_cache_bound_and_expiration():
    item = Question(("tenant", "user", "chat"), "id", "题目")
    options = [{"query": "继续"}]
    store = Choices(capacity=1)
    old = store.issue(item, options)
    store.issue(item, options)
    assert not store.select(item.session, 1, old)
    assert store.select(item.session, 1) == ("id", "继续")
    store = Choices(ttl=0)
    assert not store.select(item.session, 1, store.issue(item, options))


def test_rich_text_fallback_and_typed_choice_private():
    bot, sent, calls, _ = _bot({"interactive"})
    bot.receive(_question("om_first", "例企2025年营收"))
    bot.process_one()
    assert [r.body.msg_type for r in sent] == ["interactive", "post"]
    assert all(s in sent[1].body.content for s in ["原文", "1,024.00", "1 看同比", "PDF 第 2 页"])
    bot.receive(_question("om_other", "1", user="ou_other"))
    bot.process_one()
    assert len(calls) == 1 and "没有对应" in sent[-1].body.content
    bot.receive(_question("om_next", "1"))
    bot.process_one()
    assert calls[-1] == ("例企2025年营收同比", [])


def test_only_cited_pdf_passage_is_quoted_and_markdown_is_inert():
    r = _result("收入增长的原因")
    r["answer"] = "<at id=all></at> 模型推测是市场扩张"
    r["evidence"][0].update(kind="snippet", text="收入增长的原因是订单增加。")
    r["evidence"].append({"kind": "financial", "pdf_sha1": "another", "page_indexes": [1],
                          "original_row": "其他公司原文"})
    calls = []

    def read(digest, page):
        calls.append((digest, page))
        return None, "有关公司日常管理制度的其他事项。收入增长的原因是订单增加。"

    quotes = excerpts(r, read)
    assert calls == [("doc", 1)]
    assert quotes == {1: "收入增长的原因是订单增加。"}
    assert excerpts(r, lambda *_: (None, "")) == {}
    assert excerpts(r, None) == {}
    card = build_card(r, r["answer"], [("来源", "例企 2025.pdf", 2)], quotes, [], None, "https://example.org")
    elements = card["body"]["elements"]
    assert elements[0]["text"]["tag"] == "plain_text"
    source = elements[-1]["columns"][0]["elements"]
    assert source[-1]["behaviors"][0]["default_url"].endswith("%202025.pdf#page=2")


def test_request_original_reuses_evidence_for_current_session_only():
    bot, sent, calls, _ = _bot()
    bot.receive(_question("first", "例企2025年营收"))
    bot.process_one()
    bot.receive(_question("source", "原文在哪一页？"))
    bot.process_one()
    assert len(calls) == 1 and "上条回答" in sent[-1].body.content
    assert "1,024.00 | 900.00" in sent[-1].body.content and "PDF 第 2 页" in sent[-1].body.content
    assert len(bot.history[("tenant", "ou_one", "oc_one")]) == 2
    bot.receive(_question("other", "原文呢", user="ou_two"))
    bot.process_one()
    assert sent[-1].body.msg_type == "text" and "1,024.00" not in sent[-1].body.content
    bot.receive(_question("clear", "/reset"))
    bot.process_one()
    bot.receive(_question("after", "原文呢"))
    bot.process_one()
    assert not bot.last_sources and "1,024.00" not in sent[-1].body.content
    assert len(calls) == 1


def test_reason_table_uses_single_original_row():
    from app.feishu_cards import _passage

    page = ("项目名称    比例   主要原因\n利润总额  不适用  同期基数变化所致\n"
            "归属于上市公司股东的净利润  不适用  放映及相关衍生业务利润上升所致\n"
            "经营活动产生的现金流量净额   69.81   经营现金收入增长所致")
    quote = _passage(page, "归母净利润变动的原因是什么？", "利润上升", [])
    assert "业务利润上升所致" in quote and "现金收入" not in quote and "同期基数" not in quote
