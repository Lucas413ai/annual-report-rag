"""Run the annual-report ReAct agent as a Feishu direct-message bot."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
import json
import logging
import os
import re
from threading import Lock, Thread
from time import monotonic
from urllib.parse import quote, urlsplit
from uuid import NAMESPACE_URL, uuid5

from app.feishu_cards import MAX_CHOICES, Choices, build_card, excerpts, fallback_answer
from app.feishu_inbox import Question, SessionInbox
from src.agent.answer_style import restyle
from src.agent.persona import address, style_request


logger = logging.getLogger(__name__)
ANSWER_ERROR = "问答服务暂时不可用，请稍后重试。"
MISSING = "当前中文年报库没有找到足够的证据。可以补充公司、年份或指标。"
RESET = {"/reset", "/clear", "清空上下文", "重置对话", "清除记忆"}
SOURCE_QUERY = re.compile(
    r"(?:请|帮我|我想|能不能|可以|给我|再|发|看看|看下|看一下|显示|列出|提供|上条|上一条|刚才|的|年报)*"
    r"(?:原文|原表|出处|来源|证据|依据|引用|原文链接|数据来源|原始数据|原文出处|来源页码|页码|在哪一页|在第几页|第几页)"
    r"(?:呢|吗|在哪|在哪里|是什么|在哪一页|在第几页|发给我|给我看看|再发一次|是多少)?[?？。！!]*"
)
CONNECTION_EVENTS = {
    "connected to ": "飞书长连接已建立，可以接收单聊文本。",
    "disconnected to ": "飞书长连接已断开。",
    "trying to reconnect ": "正在重新连接飞书。",
    "connect failed": "飞书连接失败，请检查网络及应用凭证。",
    "receive message loop exit": "飞书事件监听中断。",
    "handle message failed": "飞书事件处理失败，请检查队列和订阅配置。",
    "ping failed": "飞书连接心跳失败。",
}


def safe_connection_log(record):
    """Allowlist lifecycle messages. SDK exceptions may include URLs or user text."""
    for prefix, text in CONNECTION_EVENTS.items():
        if str(record.msg).startswith(prefix):
            record.msg = text
            break
    else:
        if record.levelno < logging.WARNING:
            return False
        record.msg = "飞书 SDK 发生异常，请检查网络、应用权限和连接状态。"
    record.args = ()
    record.exc_info = record.exc_text = record.stack_info = None
    return True


def _content(result, report_name):
    if result["status"] == "error":
        return ANSWER_ERROR, []
    answer = result["answer"].strip()
    if result["status"] == "insufficient_evidence":
        return (answer if answer and answer != "N/A" else MISSING), []
    if not answer:
        raise ValueError("Empty answer.")
    sources = []
    for ref in result.get("references", ()):
        filename = ref.get("file_name") or (report_name(ref["pdf_sha1"]) if ref.get("pdf_sha1") else None)
        name = filename.replace("\\", "/").rsplit("/", 1)[-1] if filename else ref["company"]
        page = ref.get("page_index")
        number = page + 1 if type(page) is int and page >= 0 else None
        location = f"PDF 第 {number} 页" if number else "报告目录"
        label = f'[{ref["cited_index"]}] {name} · {location}'
        sources.append((label, name if filename == name else None, number))
    return answer, sources


def _plain(answer, sources):
    return "\n".join([answer, *(label for label, _, _ in sources)])


def format_reply(result, report_name):
    """Plain-text rendering for clients without post support."""
    return _plain(*_content(result, report_name))


class FeishuBot:
    """Isolate conversations and advance history only after a successful reply."""

    def __init__(self, ask, reply, report_name, *, max_query_chars, progress_delay=0.45,
                 suggest=None, read_page=None, cards=True):
        self.ask = ask
        self.reply = reply
        self.report_name = report_name
        self.max_query_chars = max_query_chars
        self.inbox = SessionInbox(self._progress if hasattr(reply, "progress") else None, progress_delay)
        self.history = OrderedDict()
        self.last_sources = {}
        self.lock = Lock()
        self.suggest = suggest
        self.read_page = read_page
        self.cards = cards
        self.choices = Choices()

    def receive(self, data):
        event = data.event
        if event is None or event.sender is None or event.message is None:
            return
        sender, message = event.sender, event.message
        if sender.sender_type != "user" or message.chat_type != "p2p" or message.message_type != "text":
            return
        user_id = sender.sender_id.open_id if sender.sender_id else None
        if not (user_id and message.chat_id and message.message_id):
            return
        try:
            payload = json.loads(message.content)
        except (TypeError, ValueError, RecursionError):
            return
        question = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(question, str) or not question.strip():
            return

        session = (sender.tenant_key, user_id, message.chat_id)
        item = Question(session, message.message_id, question.strip()[:self.max_query_chars + 1])
        if self.inbox.put(item):
            logger.info("已收到飞书单聊文本。等待数=%d", self.inbox.qsize())

    def card_action(self, data):
        """Acknowledge immediately. Only the per-session worker may run retrieval or send replies."""
        from lark_oapi.event.callback.model.p2_card_action_trigger import P2CardActionTriggerResponse

        def toast(kind, content):
            return P2CardActionTriggerResponse({"toast": {"type": kind, "content": content}})

        expired = toast("info", "此选项已过期或不属于当前会话，请重新提问。")
        event, header = data.event, data.header
        if not (header and header.event_id and event and event.operator and event.context and event.action):
            return expired
        operator, payload = event.operator, event.action.value
        session = (operator.tenant_key or header.tenant_key, operator.open_id, event.context.open_chat_id)
        if not all(session) or not isinstance(payload, dict) or not isinstance(payload.get("ticket"), str):
            return expired
        selected = self.choices.select(session, payload.get("choice"), payload["ticket"])
        if not selected:
            return expired
        message_id, question = selected
        try:
            accepted = self.inbox.put(Question(session, message_id, question, action_id=header.event_id))
        except RuntimeError:
            return toast("error", "当前查询较多，请稍后再试。")
        if accepted:
            logger.info("已收到飞书卡片追问。等待数=%d", self.inbox.qsize())
            return toast("info", "正在查询，结果会发到当前会话。")
        return toast("info", "已经收到这次追问。")

    def _progress(self, message_id, received):
        try:
            self.reply.progress(message_id)
            logger.info("飞书处理提示已发送。耗时=%.0fms", (monotonic() - received) * 1000)
        except Exception as error:
            logger.warning("Feishu progress failed: %s", type(error).__name__)

    def _answer(self, item, history):
        if len(item.text) > self.max_query_chars:
            return f"请把问题缩短到 {self.max_query_chars} 字以内后重发。", [], None
        if item.text.casefold() in RESET:
            with self.lock:
                self.history.pop(item.session, None)
                self.last_sources.pop(item.session, None)
            self.choices.clear(item.session)
            return "已清空本次对话的上下文。可以开始新的提问了。", [], None
        try:
            result = self.ask(item.text, [dict(entry) for entry in history])
            answer, sources = _content(result, self.report_name)
            return answer, sources, result if result["status"] != "error" else None
        except Exception as error:
            logger.error("Agent response failed: %s", type(error).__name__)
            return ANSWER_ERROR, [], None

    def _deliver(self, item, answer, sources, result):
        reply = self.reply.for_action(item.action_id) if item.action_id else self.reply
        ticket = None
        if result and self.suggest and not result.get("plain_reply"):
            options, quotes = [], {}
            try:
                quotes = excerpts(result, self.read_page)
                options = self.suggest(result)[:MAX_CHOICES if result.get("menu_options") else 3]
            except Exception as error:
                logger.warning("Feishu enrichment unavailable: %s", type(error).__name__)
            if options:
                ticket = self.choices.issue(item, options, menu=bool(result.get("menu_options")))
            card = None
            if self.cards and hasattr(reply, "card"):
                try:
                    card = build_card(result, answer, sources, quotes, options, ticket, reply.base)
                except Exception as error:
                    logger.warning("Feishu card unavailable: %s", type(error).__name__)
            try:
                if card and reply.card(item.message_id, card):
                    logger.info("飞书交互卡片已发送。原文数=%d 追问数=%d", len(quotes), len(options))
                    return
                answer = fallback_answer(answer, quotes, options)
            except Exception:
                self.choices.revoke(ticket)
                raise
        try:
            if sources and hasattr(reply, "post"):
                reply.post(item.message_id, answer, sources)
            else:
                reply(item.message_id, _plain(answer, sources))
        except Exception:
            self.choices.revoke(ticket)
            raise

    def process_one(self):
        item = self.inbox.get()
        started = monotonic()
        try:
            with self.lock:
                history = self.history.get(item.session, [])
                previous = self.last_sources.get(item.session)
            if self.suggest and len(item.text) <= self.max_query_chars and SOURCE_QUERY.fullmatch(
                    "".join(address(item.text).split())):
                item.finish_notice()
                if previous:
                    _, sources = _content(previous, self.report_name)
                    self._deliver(item, "以下为上条回答的引用，页码按 PDF 阅读器计数。", sources,
                                  dict(previous, expand_sources=True))
                else:
                    self.reply(item.message_id, "上一条回答没有可展示的年报出处。请先问一项具体数据或年报内容。")
                logger.info("飞书回复已发送。查看引用。")
                return
            if previous and self.suggest and len(item.text) <= self.max_query_chars:
                revised = restyle(previous, style_request(item.text))
                if revised:
                    item.finish_notice()
                    answer, sources = _content(revised, self.report_name)
                    self._deliver(item, answer, sources, revised)
                    logger.info("飞书回复已发送。复用已核验出处。")
                    return
            numbered = (self.suggest and item.text.isascii() and item.text.isdigit()
                        and len(item.text) <= 2 and 1 <= int(item.text) <= MAX_CHOICES)
            menu_query = self.choices.menu_query(item.session, item.text) if self.suggest else None
            if numbered:
                selection = self.choices.select(item.session, int(item.text))
                if not selection:
                    item.finish_notice()
                    self.reply(item.message_id, "没有对应的选项，请回复最新卡片的序号，或直接输入问题。")
                    return
                item.text = selection[1]
            elif menu_query:
                item.text = menu_query
            answer, sources, result = self._answer(item, [] if numbered or item.action_id or menu_query else history)
            item.finish_notice()
            self._deliver(item, answer, sources, result)
            logger.info(
                "飞书回复已发送。排队=%.0fms 总耗时=%.0fms 引用数=%d",
                (started - item.received) * 1000, (monotonic() - item.received) * 1000, len(sources),
            )
            if result and not result.get("preserve_context"):
                with self.lock:
                    self.history[item.session] = (history + [
                        {"role": "user", "content": result.get("history_question", item.text)},
                        {"role": "assistant", "content": answer},
                    ])[-8:]
                    self.history.move_to_end(item.session)
                    if sources and self.suggest:
                        self.last_sources[item.session] = {k: result[k] for k in (
                            "route", "query", "resolved_query", "status", "answer", "references", "evidence",
                            "operation", "requested_metrics", "choice_scope", "calculations") if k in result}
                    elif result.get("route") != "conversation":
                        self.last_sources.pop(item.session, None)
                    if len(self.history) > 128:
                        evicted, _ = self.history.popitem(last=False)
                        self.last_sources.pop(evicted, None)
        except Exception as error:
            logger.error("Feishu reply failed: %s", type(error).__name__)
        finally:
            self.inbox.task_done(item)

    def serve(self):
        while True:
            self.process_one()


class _MessageReplier:
    def __init__(self, client, report_base_url):
        self.client = client
        self.action_id = ""
        self.base = report_base_url.strip().rstrip("/")
        if self.base:
            parsed = urlsplit(self.base)
            if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                    or parsed.query or parsed.fragment or "\\" in self.base or " " in self.base):
                raise ValueError("FEISHU_REPORT_BASE_URL 需填写不带凭证、查询参数和片段的 HTTPS 目录。")

    def for_action(self, event_id):
        replier = copy(self)
        replier.action_id = event_id
        return replier

    def _send(self, message_id, kind, content, phase):
        from lark_oapi.api.im.v1 import ReplyMessageRequest, ReplyMessageRequestBody

        # Progress and the final answer reply to the same message but have distinct IDs.
        suffix = f":{self.action_id}" if self.action_id else ""
        identifier = uuid5(NAMESPACE_URL, f"feishu-bot:{message_id}:{phase}{suffix}")
        request = ReplyMessageRequest.builder().message_id(message_id).request_body(
            ReplyMessageRequestBody.builder()
            .msg_type(kind).content(content).uuid(str(identifier)).build()
        ).build()
        response = self.client.im.v1.message.reply(request)
        if response.success():
            return True
        code = getattr(response, "code", None)
        if kind == "interactive" and code in (230001, 230025, 230099):
            logger.warning("飞书卡片格式或长度受限，改用带序号的回复。code=%d", code)
            return False
        if kind == "post" and code in (230001, 230025):
            logger.warning("飞书富文本格式或长度受限，改用文本。code=%d", code)
            return False
        logger.error("Feishu reply returned error code %s.", code if type(code) is int else "unknown")
        raise RuntimeError("Feishu refused the reply.")

    def __call__(self, message_id, text):
        self._send(message_id, "text", json.dumps({"text": text}, ensure_ascii=False), "answer")

    def progress(self, message_id):
        self._send(message_id, "text", json.dumps({"text": "已收到，正在处理你的问题。"}, ensure_ascii=False), "progress")

    def card(self, message_id, card):
        content = json.dumps(card, ensure_ascii=False, separators=(",", ":"))
        return len(content.encode("utf-8")) <= 26_000 and self._send(message_id, "interactive", content, "card")

    def post(self, message_id, answer, sources):
        rows = [
            [{"tag": "text", "text": answer}],
            [{"tag": "text", "text": "年报来源", "style": ["bold"]}],
        ]
        for label, filename, page in sources:
            node = {"tag": "text", "text": label}
            if self.base and filename and filename.lower().endswith(".pdf"):
                href = f"{self.base}/{quote(filename, safe='')}"
                node.update(tag="a", href=href + (f"#page={page}" if page else ""))
            rows.append([node])
        content = json.dumps({"zh_cn": {"content": rows}}, ensure_ascii=False, separators=(",", ":"))
        # Leave room for server-side rich-text expansion; retain every citation on fallback.
        if len(content.encode("utf-8")) > 26_000 or not self._send(message_id, "post", content, "post"):
            self(message_id, _plain(answer, sources))


def message_replier(client, report_base_url=""):
    return _MessageReplier(client, report_base_url)


def main():
    from src.config import DATA_DIR, DEEPSEEK_API_KEY, INDEX_DIR

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logger.setLevel(logging.INFO)
    app_id = os.getenv("FEISHU_APP_ID", "").strip()
    app_secret = os.getenv("FEISHU_APP_SECRET", "").strip()
    if not app_id or not app_secret:
        raise SystemExit("请先在环境变量或项目 .env 配置 FEISHU_APP_ID 和 FEISHU_APP_SECRET。")
    if not DEEPSEEK_API_KEY.strip() or DEEPSEEK_API_KEY == "your_api_key_here":
        raise SystemExit("请先在环境变量或项目 .env 配置 DEEPSEEK_API_KEY，以启用 ReAct 问答。")
    if not (INDEX_DIR / "index_meta.json").is_file():
        raise SystemExit(f"未找到中文年报索引。请先按 README 构建索引，当前目录为 {INDEX_DIR}。")
    try:
        workers = int(os.getenv("FEISHU_WORKERS", "4"))
        if not 1 <= workers <= 8:
            raise ValueError
    except ValueError:
        raise SystemExit("FEISHU_WORKERS 需设为 1 至 8 之间的整数。") from None

    try:
        import lark_oapi as lark
    except ModuleNotFoundError as error:
        if error.name != "lark_oapi":
            raise
        raise SystemExit("请先运行 python -m pip install -r requirements-feishu.txt。") from None

    from src.agent.agent import MAX_QUERY_CHARS, ReActAgent
    from src.agent.assistant import AnnualReportAssistant
    from src.agent.tools import ReportCatalog
    from src.pipeline.rag_pipeline import RAGPipeline

    agent = ReActAgent(RAGPipeline(use_rewrite=False), pdf_dir=DATA_DIR, use_rewrite=False)
    assistant = AnnualReportAssistant(agent)
    catalog = ReportCatalog(DATA_DIR)
    catalog.reports()

    def report_name(report_id):
        report = catalog.get(report_id)
        return report.path.name if report else None

    sdk_logger = logging.getLogger("Lark")
    sdk_logger.addFilter(safe_connection_log)
    sdk_logger.propagate = False
    open_api = (
        lark.Client.builder().app_id(app_id).app_secret(app_secret)
        .timeout(10).log_level(lark.LogLevel.WARNING).build()
    )
    reply = message_replier(open_api, os.getenv("FEISHU_REPORT_BASE_URL", ""))
    bot = FeishuBot(assistant.ask, reply, report_name, max_query_chars=MAX_QUERY_CHARS,
                    suggest=assistant.suggestions, read_page=catalog.read_page,
                    cards=os.getenv("FEISHU_CARDS", "1") != "0")
    handler = (lark.EventDispatcherHandler.builder("", "").register_p2_im_message_receive_v1(bot.receive)
               .register_p2_card_action_trigger(bot.card_action).build())
    receiver = lark.ws.Client(app_id, app_secret, event_handler=handler, log_level=lark.LogLevel.INFO)
    for number in range(workers):
        Thread(target=bot.serve, name=f"feishu-answer-{number}", daemon=True).start()
    print(f"正在连接飞书开放平台。单聊工作线程数为 {workers}，请保持本进程运行。", flush=True)
    try:
        receiver.start()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        raise SystemExit(f"飞书监听已停止（{type(error).__name__}），请检查连接和应用配置。") from None


if __name__ == "__main__":
    main()
