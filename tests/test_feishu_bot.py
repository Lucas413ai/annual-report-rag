import json
from types import SimpleNamespace

import pytest

from app.feishu_bot import FeishuBot, message_replier


def test_private_text_deduplication_history_and_citations():
    replies, calls = [], []

    def ask(question, history):
        calls.append((question, list(history)))
        return {
            "status": "answered", "answer": "营业收入可在原报告查看。 [1]",
            "references": [{"pdf_sha1": "a" * 40, "company": "晶方科技", "page_index": 5, "cited_index": 1}],
        }

    bot = FeishuBot(ask, lambda *args: replies.append(args),
                    lambda digest: "晶方科技：2025年年度报告.pdf", max_query_chars=2000)

    def event(message_id, user_id="ou_first", chat_type="p2p"):
        return SimpleNamespace(event=SimpleNamespace(
            sender=SimpleNamespace(sender_type="user", tenant_key="tenant",
                                   sender_id=SimpleNamespace(open_id=user_id)),
            message=SimpleNamespace(
                chat_type=chat_type, chat_id="oc_chat", message_type="text", message_id=message_id,
                content=json.dumps({"text": f"问题 {message_id}"}),
            ),
        ))

    bot.receive(event("om_group", chat_type="group"))
    bot.receive(event("om_first"))
    bot.receive(event("om_first"))
    bot.receive(event("om_followup"))
    bot.receive(event("om_other", user_id="ou_other"))
    while not bot.inbox.empty():
        bot.process_one()

    assert [reply[0] for reply in replies] == ["om_first", "om_followup", "om_other"]
    assert "晶方科技：2025年年度报告.pdf · PDF 第 6 页" in replies[0][1]
    assert calls[0][1] == calls[2][1] == []
    assert calls[1][1][0] == {"role": "user", "content": "问题 om_first"}


def test_feishu_sdk_dispatches_message_and_builds_real_reply_request():
    sdk = pytest.importorskip("lark_oapi")
    requests = []

    def fake_api(request):
        requests.append(request)
        return SimpleNamespace(success=lambda: True)

    client = SimpleNamespace(im=SimpleNamespace(v1=SimpleNamespace(message=SimpleNamespace(reply=fake_api))))
    bot = FeishuBot(lambda question, history: {"status": "answered", "answer": question},
                    message_replier(client), lambda digest: None, max_query_chars=2000)
    dispatcher = (
        sdk.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(bot.receive)
        .build()
    )
    payload = {
        "schema": "2.0",
        "header": {"event_id": "event", "event_type": "im.message.receive_v1", "tenant_key": "tenant"},
        "event": {
            "sender": {"sender_type": "user", "tenant_key": "tenant", "sender_id": {"open_id": "ou_user"}},
            "message": {
                "message_id": "om_question", "chat_id": "oc_chat", "chat_type": "p2p",
                "message_type": "text", "content": json.dumps({"text": "营业收入是多少？"}),
            },
        },
    }
    dispatcher._do_without_validation(json.dumps(payload).encode("utf-8"))
    assert bot.inbox.qsize() == 1
    bot.process_one()
    request, = requests
    assert request.paths["message_id"] == "om_question"
    assert json.loads(request.body.content) == {"text": "营业收入是多少？"}
    assert request.body.msg_type == "text" and request.body.uuid


def _question(mid, text="问题", user="ou_one", tenant="tenant", chat="oc_one"):
    return SimpleNamespace(event=SimpleNamespace(
        sender=SimpleNamespace(sender_type="user", tenant_key=tenant, sender_id=SimpleNamespace(open_id=user)),
        message=SimpleNamespace(
            chat_type="p2p", chat_id=chat, message_type="text", message_id=mid,
            content=json.dumps({"text": text}),
        ),
    ))


def _fake_client(handler):
    return SimpleNamespace(im=SimpleNamespace(v1=SimpleNamespace(message=SimpleNamespace(reply=handler))))


def _annual_answer():
    return {
        "status": "answered", "answer": "年报内容 [1]",
        "references": [{"file_name": "示例 企业#2025.pdf", "page_index": 5, "cited_index": 1}],
    }


def test_cross_session_parallelism_same_session_order_and_in_flight_dedup():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    first_started, release = Event(), Event()
    calls, replies = [], []

    def ask(text, history):
        calls.append((text, history))
        if text == "首问":
            first_started.set()
            release.wait(5)
        return {"status": "chat", "answer": text + "答"}

    bot = FeishuBot(ask, lambda mid, _: replies.append(mid), lambda _: None, max_query_chars=100)
    bot.receive(_question("m1", "首问"))
    bot.receive(_question("m2", "追问"))
    bot.receive(_question("m3", "其他人", user="ou_two"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(bot.process_one)
        try:
            assert first_started.wait(2)
            bot.receive(_question("m1", "重复投递"))
            pool.submit(bot.process_one).result(timeout=2)
            assert replies == ["m3"]
            assert bot.inbox.qsize() == 1
        finally:
            release.set()
        first.result(timeout=2)
    bot.process_one()
    bot.receive(_question("m2", "已完成的重复投递"))
    assert bot.inbox.empty()
    assert replies == ["m3", "m1", "m2"]
    assert calls == [
        ("首问", []), ("其他人", []),
        ("追问", [{"role": "user", "content": "首问"}, {"role": "assistant", "content": "首问答"}]),
    ]


def test_rich_post_with_encoded_source_and_separate_progress_id():
    pytest.importorskip("lark_oapi")
    from threading import Event
    from urllib.parse import quote

    progress_sent = Event()
    requests = []

    def send(request):
        requests.append(request)
        if request.body.msg_type == "text":
            progress_sent.set()
        return SimpleNamespace(success=lambda: True)

    def ask(*args):
        if not progress_sent.wait(3):
            raise TimeoutError
        return _annual_answer()

    reply = message_replier(_fake_client(send), "https://example.org/reports/")
    bot = FeishuBot(ask, reply, lambda _: None, max_query_chars=100, progress_delay=0.01)
    bot.receive(_question("m1"))
    bot.process_one()
    notice, answer = requests
    assert notice.body.uuid != answer.body.uuid
    assert notice.paths == answer.paths
    assert notice.body.msg_type == "text" and answer.body.msg_type == "post"
    rows = json.loads(answer.body.content)["zh_cn"]["content"]
    assert rows[0][0]["text"] == "年报内容 [1]"
    assert rows[1][0]["style"] == ["bold"]
    assert rows[2][0]["tag"] == "a"
    assert rows[2][0]["href"] == "https://example.org/reports/" + quote("示例 企业#2025.pdf") + "#page=6"
    assert "PDF 第 6 页" in rows[2][0]["text"]


def test_post_fallback_on_format_rejection_only_and_no_local_link():
    pytest.importorskip("lark_oapi")
    requests = []

    def send(request):
        requests.append(request)
        return SimpleNamespace(success=lambda: request.body.msg_type == "text", code=230001)

    bot = FeishuBot(lambda *args: _annual_answer(), message_replier(_fake_client(send)), lambda _: None,
                    max_query_chars=100, progress_delay=10)
    bot.receive(_question("m1"))
    bot.process_one()
    rich, plain = requests
    assert rich.body.msg_type == "post"
    assert json.loads(rich.body.content)["zh_cn"]["content"][2][0]["tag"] == "text"
    assert rich.body.uuid != plain.body.uuid
    assert plain.body.msg_type == "text"
    assert "示例 企业#2025.pdf · PDF 第 6 页" in json.loads(plain.body.content)["text"]
    assert len(bot.history) == 1

    requests.clear()

    def refused(request):
        requests.append(request)
        return SimpleNamespace(success=lambda: False, code=230013)

    bot = FeishuBot(lambda *args: _annual_answer(), message_replier(_fake_client(refused)), lambda _: None,
                    max_query_chars=100, progress_delay=10)
    bot.receive(_question("m2"))
    bot.process_one()
    assert len(requests) == 1 and not bot.history


def test_reset_history_bounds_tenant_isolation_errors_and_max_length(caplog):
    calls, replies = [], []

    def ask(text, history):
        calls.append((text, history))
        if text == "问题异常":
            raise RuntimeError("private-agent-failure")
        if text == "证据不足":
            return {"status": "insufficient_evidence", "answer": "当前缺少这份年报。"}
        return {"status": "clarification", "answer": "请问是哪一年？"}

    bot = FeishuBot(ask, lambda _, answer: replies.append(answer), lambda _: None, max_query_chars=8)
    for i in range(5):
        bot.receive(_question(str(i), f"提问{i}"))
        bot.process_one()
    bot.receive(_question("0", "新租户", tenant="other"))
    bot.receive(_question("6", "问题异常"))
    bot.receive(_question("7", "太长了" * 5))
    bot.receive(_question("8", "证据不足"))
    bot.receive(_question("9", "/reset"))
    bot.receive(_question("10", "新问题"))
    while not bot.inbox.empty():
        bot.process_one()
    assert calls[5] == ("新租户", [])
    assert calls[6][1] == calls[7][1] and len(calls[7][1]) == 8
    assert calls[7][1][0] == {"role": "user", "content": "提问1"}
    assert "暂时不可用" in replies[6] and "缩短" in replies[7]
    assert replies[8] == "当前缺少这份年报。"
    assert calls[-1] == ("新问题", [])
    assert "private-agent-failure" not in caplog.text
    assert "问题异常" not in caplog.text


def test_failed_notice_does_not_suppress_answer_or_leak_payload(caplog):
    from threading import Event

    sent = Event()
    replies = []

    class Reply:
        def progress(self, mid):
            sent.set()
            raise RuntimeError("private-message")

        def __call__(self, mid, text):
            replies.append(text)

    def ask(*args):
        if not sent.wait(3):
            raise TimeoutError
        return {"status": "chat", "answer": "收到"}

    bot = FeishuBot(ask, Reply(), lambda _: None, max_query_chars=100, progress_delay=0.01)
    bot.receive(_question("m1"))
    bot.process_one()
    assert replies == ["收到"] and "private-message" not in caplog.text


def test_saturated_queue_accepts_redelivery_after_capacity_recovers():
    from app.feishu_inbox import Question, SessionInbox

    inbox = SessionInbox(capacity=1)
    item = Question(("tenant", "user", "chat"), "m1", "首问")
    next_item = Question(item.session, "m2", "追问")
    assert inbox.put(item)
    assert not inbox.put(item)
    with pytest.raises(RuntimeError, match="full"):
        inbox.put(next_item)
    inbox.task_done(inbox.get())
    assert inbox.put(next_item)
    assert inbox.get() == next_item
    inbox.task_done(next_item)


@pytest.mark.parametrize("url", ["http://example.org", "https://user@example.org", "https://example.org/?key=demo"])
def test_rejects_unsafe_source_base_urls(url):
    with pytest.raises(ValueError):
        message_replier(None, url)


def test_sdk_log_filter_removes_payloads_urls_and_exception_text():
    import logging
    from app.feishu_bot import safe_connection_log

    for level, message in [
        (logging.INFO, "connected to wss://example.org/?token=private-value"),
        (logging.ERROR, "handle message failed, err: private-value"),
        (logging.WARNING, "unrecognized warning private-value"),
    ]:
        record = logging.LogRecord("Lark", level, __file__, 1, message, (), None)
        record.exc_text = "private-value"
        record.stack_info = "private-value"
        assert safe_connection_log(record)
        assert "private-value" not in logging.Formatter().format(record)
