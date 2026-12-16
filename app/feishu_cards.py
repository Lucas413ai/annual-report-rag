"""Build private Feishu cards from cited PDF pages and server-side follow-up choices."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
import re
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from urllib.parse import quote


logger = logging.getLogger(__name__)
MAX_CHOICES = 12


@dataclass(frozen=True)
class FollowUp:
    session: tuple
    message_id: str
    questions: tuple[str, ...]
    expires: float
    menu_labels: tuple[str, ...] = ()


class Choices:
    """The client gets an opaque ticket and a number, never an executable prompt."""

    def __init__(self, capacity=512, ttl=12 * 3600):
        self._items = OrderedDict()
        self._lock = Lock()
        self._capacity = capacity
        self._ttl = ttl

    def issue(self, item, options, *, menu=False):
        ticket = token_urlsafe(18)
        labels = tuple(o["label"] for o in options) if menu else ()
        with self._lock:
            self._items[ticket] = FollowUp(item.session, item.message_id,
                                           tuple(o["query"] for o in options), monotonic() + self._ttl, labels)
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)
        return ticket

    def revoke(self, ticket):
        with self._lock:
            self._items.pop(ticket, None)

    def clear(self, session):
        with self._lock:
            for token in [key for key, value in self._items.items() if value.session == session]:
                del self._items[token]

    def select(self, session, number, ticket=None):
        if type(number) is not int or number < 1:
            return None
        with self._lock:
            if ticket is None:
                row = next((r for r in reversed(self._items.values()) if r.session == session), None)
            elif isinstance(ticket, str) and 0 < len(ticket) <= 64:
                row = self._items.get(ticket)
            else:
                return None
            if (not row or row.session != session or monotonic() >= row.expires
                    or number > len(row.questions)):
                return None
            return row.message_id, row.questions[number - 1]

    def menu_query(self, session, text):
        with self._lock:
            row = next((r for r in reversed(self._items.values()) if r.session == session), None)
            if row and monotonic() < row.expires and text in row.menu_labels:
                return row.questions[row.menu_labels.index(text)]
        return None


def _grams(text):
    text = re.sub(r"\s+", "", text).casefold()
    return {text[i:i + 3] for i in range(len(text) - 2)}


def _passage(page, query, answer, evidence):
    """Rank only verbatim stretches of the actual page. Never display model prose as a quote."""
    question_terms, answer_terms = _grams(query), _grams(answer)
    snippets = _grams(" ".join(r["text"] for r in evidence if r["kind"] == "snippet"))
    best, selected = 0, ""
    page = re.sub(r"^[^\n]{0,90}20\d{2}\s*年年度报告(?:全文|摘要)?\s*\n", "", page.strip())
    page = re.sub(r"\n\s*\d+\s*/\s*\d+$", "", page)
    # Financial change explanations are often printed as rows with no terminating punctuation.
    # Use only a complete single row with the requested label, never a neighbour's explanation.
    if re.search("原因|解释|为什么|扭亏|为啥", query) and re.search("主要原因|变动原因", page):
        labels = {"扣非归母净利润": ("归属于上市公司股东的扣除非经常性损益的净利润",),
                  "归母净利润": ("归属于上市公司股东的净利润", "归属于母公司股东的净利润"),
                  "经营现金流净额": ("经营活动产生的现金流量净额",),
                  "营业收入": ("营业收入", "营业总收入"), "营收": ("营业收入", "营业总收入")}
        wanted = next((names for metric, names in labels.items() if metric in query), ())
        for line in page.splitlines():
            cells = re.split(r"\s+", line.strip(), maxsplit=2)
            if (len(cells) == 3 and cells[0] in wanted and len(cells[2]) >= 6
                    and re.fullmatch(r"不适用|[-+−]?\d+(?:\.\d+)?%?", cells[1])
                    and re.search(r"[\u4e00-\u9fff]", cells[2])):
                return "  ".join(cells)
    page = re.sub(r"(?<=\S)\s*\n\s*(?=\S)", "\n", page)
    for paragraph in re.split(r"\n(?=\d+[、.]|[（(][一二三四五六七八九十0-9]+[)）])|(?<=[。！？；])", page):
        part = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", paragraph)
        part = re.sub(r"\s+", " ", part).strip()
        if len(part) < 9:
            continue
        for start in range(0, len(part), 100):
            segment = part[start:start + 170]
            grams = _grams(segment)
            overlap = len(grams & answer_terms) + 3 * len(grams & question_terms)
            if not overlap and not (grams & snippets):
                continue
            score = (overlap + min(9, len(grams & snippets) / 4)) / max(50, len(segment)) ** .55
            if "原因" in query or "解释" in query:
                if "变动原因说明" in segment and "营业收入" in segment and "营业收入" in query:
                    score += 10
            if score > best:
                best = score
                selected = ("…" if start else "") + segment + ("…" if start + 170 < len(part) else "")
            if start + 170 >= len(part):
                break
    return selected


def _table(rows):
    # Some PDF labels wrap within the same cell. Preserve signs, decimals and column order.
    lines = []
    for row in rows:
        for line in row["original_row"].splitlines():
            if line.startswith("单位"):
                cells = line.split(" | ")
                change = "".join(cells[2:-1])
                if len(cells) > 4 and re.fullmatch(r"本[年期]末?比上年(?:同期)?末?增减(?:[（(]%[)）])?", change):
                    line = " | ".join([*cells[:2], change, cells[-1]])
            else:
                line = line.replace(" | （元）", "（元）")
                line = re.sub(r"(?<=[\u4e00-\u9fff]) \| (?=[\u4e00-\u9fff])", "", line)
            if line and line not in lines:
                lines.append(line)
    return "\n".join(lines)


def excerpts(result, read_page):
    quotes = {}
    for ref in result.get("references", ()):
        if len(quotes) >= (8 if result.get("expand_sources") or result.get("operation") == "briefing" else 3):
            break
        page, digest = ref.get("page_index"), ref.get("pdf_sha1")
        if type(page) is not int or page < 0 or not digest:
            continue
        records = [r for r in result.get("evidence", ()) if r.get("pdf_sha1") == digest
                   and page in r.get("page_indexes", ())]
        financial = [r for r in records if r["kind"] in ("financial", "identifier") and r.get("original_row")]
        narrative = [r for r in records if r["kind"] in ("snippet", "page")]
        text = _table(financial)
        if narrative and read_page:
            try:
                _, raw = read_page(digest, page)
                passage = _passage(raw, result.get("resolved_query", result["query"]), result["answer"], narrative)
                if passage:
                    text = (text + "\n" + passage).strip()
            except Exception as error:
                logger.warning("PDF excerpt unavailable: %s", type(error).__name__)
        if text:
            quotes[ref["cited_index"]] = text if len(text) <= 520 else text[:519] + "…"
    return quotes


def _text(content):
    return {"tag": "plain_text", "content": content}


def _block(content, size="normal", color="default"):
    return {"tag": "div", "text": dict(_text(content), text_size=size, text_color=color)}


def _display_excerpt(text, result, ref):
    """Only shorten a table when each selected column is unambiguous and matches a verified fact."""
    lines = text.splitlines()
    if result.get("expand_sources") or not lines or not lines[0].startswith("单位：元；") or len(lines) < 2:
        return text
    header = lines[0].split("；", 1)[1].split(" | ")
    entries = [row for row in result.get("evidence", ()) if row.get("kind") == "financial"
               and row.get("pdf_sha1") == ref.get("pdf_sha1")
               and ref.get("page_index") in row.get("page_indexes", ())]
    display = []
    for line in lines[1:]:
        name, *cells = line.split(" | ")
        if not cells and display:
            display.append(line)
            continue
        if len(header) != len(cells) or not cells:
            return text
        selected = []
        for title, value in zip(header, cells):
            if any(str(r.get("year")) in title and value.replace(",", "") == r.get("amount") for r in entries):
                selected.append(f"{title}　{value}")
        if not selected:
            return text
        display.append(name + ("" if "（元）" in name else "　单位：元") + "\n" + "\n".join(selected))
    return "\n\n".join(display)


def _conclusion(result, answer):
    if result.get("menu_intro"):
        return [_block(result["menu_intro"])]
    if result.get("operation") == "briefing" and not result.get("expand_sources"):
        blocks = []
        parts = re.split(r"(?:\n+|(?<=。))(?=(?:主业变化|利润与现金|值得跟踪)[：:])", answer)
        for part in parts:
            matched = re.fullmatch(r"(主业变化|利润与现金|值得跟踪)[：:]\s*(.+)", part.strip(), re.S)
            if matched:
                blocks.extend([{"tag": "markdown", "content": "**" + matched[1] + "**"}, _block(matched[2])])
            elif part.strip():
                blocks.append(_block(part.strip(), "heading-4" if len(part) < 90 else "normal"))
        return blocks
    presentation = result.get("presentation")
    if presentation and not result.get("expand_sources"):
        rows = [_block(presentation["headline"], "heading-4")]
        for index, cells in enumerate(presentation["rows"]):
            cols = []
            for i, value in enumerate(cells):
                text = _block(value, "normal" if i else "notation", "default" if i else "grey")
                text["text"]["text_align"] = "left" if i == 0 else "right"
                cols.append({"tag": "column", "width": "weighted", "weight": 3 if i else 2,
                             "vertical_align": "center", "elements": [text]})
            rows.append({"tag": "column_set", "flex_mode": "none", "horizontal_spacing": "4px",
                         "background_style": "grey" if index % 2 == 0 else "default", "columns": cols})
        return [*rows, _block(presentation["note"], "notation", "grey")]
    # Give the size of a single figure first, with the exact yuan amount directly underneath.
    if result.get("route") == "finance" and len(result.get("evidence", ())) == 1:
        match = re.fullmatch(r"(.+?)：([-\d,.]+ 元)（约 ([-\d,.]+ [万亿]元)） (\[\d+\])", answer)
        if match:
            scope, exact, compact, citation = match.groups()
            return [_block(scope), _block("约 " + compact, "heading-1"), _block(f"{exact}  {citation}")]
    first, sep, rest = answer.partition("\n")
    if sep and result.get("route") == "finance" and len(first) < 60 and not first.endswith("]"):
        return [_block(first, "heading-4"), _block(rest)]
    return [_block(answer)]


def _title(result):
    if result.get("menu_title"):
        return result["menu_title"]
    if result.get("expand_sources"):
        return "上条回答 · 年报原文"
    if result["status"] == "clarification":
        return "请确认查询口径"
    if result["status"] == "insufficient_evidence":
        return "还缺少可核对的证据"
    names = list(dict.fromkeys(r.get("company") for r in result.get("references", ()) if r.get("company")))
    if not names:
        return "可查询的中文年报" if result.get("route") == "catalog" else "年报问答助手"
    if result.get("operation") == "briefing":
        return f"{names[0]}  ·  {result['choice_scope']['year']} 年报解读"
    if result.get("operation") == "ticker":
        return f"{names[0]}  ·  股票代码"
    if result.get("operation") in ("margin", "trend"):
        metric = result["requested_metrics"][0]
        label = metric + (" · 三年趋势" if result["operation"] == "trend" else "")
        return " / ".join(names[:3]) + "  ·  " + label
    if len(names) > 1:
        return "企业对比  ·  " + " / ".join(names[:3])
    facts = [r for r in result.get("evidence", ()) if r.get("kind") == "financial" and r.get("metric")]
    title = "年报解读"
    if "风险" in result.get("resolved_query", result.get("query", "")):
        title = "经营风险"
    elif result.get("route") == "finance" and facts:
        metrics = list(dict.fromkeys(r["metric"] for r in facts))
        title = "业绩概览" if len(metrics) > 1 else metrics[0]
        if ("同比" in result["answer"] or "同比" in result["query"]) and len(metrics) == 1:
            title += "同比"
    return f"{names[0]}  ·  {title}"


def build_card(result, answer, sources, quotes, options, ticket, base=""):
    # Raw PDF text and model output must never be interpreted as Feishu Markdown or @mentions.
    answer = re.sub(r"(?<=[：；。])(?=[1-9][）、])", "\n", answer)
    elements = _conclusion(result, answer)
    if sources:
        elements.extend([{"tag": "hr"}, {"tag": "markdown",
                         "content": "**年报原文 · 节选**" if quotes else "**年报出处**"}])
        evidence_blocks = []
        for ref, (label, filename, page) in zip(result["references"], sources):
            excerpt = quotes.get(ref["cited_index"])
            source = []
            if excerpt:
                source.append(_block(_display_excerpt(excerpt, result, ref)))
            if base and filename and filename.lower().endswith(".pdf"):
                link = f"{base}/{quote(filename, safe='')}" + (f"#page={page}" if page else "")
                source.append({"tag": "button", "text": _text(label), "type": "primary_text",
                               "behaviors": [{"type": "open_url", "default_url": link}]})
            else:
                source.append(_block(label, "notation", "grey"))
            evidence_blocks.append({"tag": "column_set", "flex_mode": "none", "background_style": "grey",
                                    "columns": [{"tag": "column", "width": "weighted", "weight": 1,
                                                 "padding": "10px", "elements": source}]})
        if len(evidence_blocks) > 1 and not result.get("expand_sources"):
            elements.append(evidence_blocks[0])
            elements.append({"tag": "collapsible_panel", "expanded": False,
                             "header": {"title": {"tag": "markdown", "content": f"**查看其余 {len(evidence_blocks)-1} 处引用**"},
                                        "icon": {"tag": "standard_icon", "token": "down-small-ccm_outlined"},
                                        "icon_position": "follow_text", "icon_expanded_angle": -180},
                             "elements": evidence_blocks[1:]})
        else:
            elements.extend(evidence_blocks)
    if options:
        menu = bool(result.get("menu_options"))
        grid = menu and len(options) > 3
        columns = []
        for index, option in enumerate(options, 1):
            button = {"tag": "button", "text": _text(f"{index} {option['label']}"),
                      "type": "primary" if index == 1 and not grid else "default", "width": "fill",
                      "behaviors": [{"type": "callback", "value": {"ticket": ticket, "choice": index}}]}
            columns.append({"tag": "column", "width": "weighted", "weight": 1, "elements": [button]})
        heading = result.get("menu_prompt") or ("请选择" if result["status"] == "clarification" else "猜你想问")
        elements.extend([{"tag": "hr"}, {"tag": "markdown", "content": f"**{heading}**　点击或回复序号"}])
        width = 2 if grid else 3
        for i in range(0, len(columns), width):
            elements.append({"tag": "column_set", "flex_mode": "none" if grid else "stretch",
                             "columns": columns[i:i+width]})
    return {"schema": "2.0", "config": {"enable_forward": False, "summary": {"content": answer[:80]}},
            "header": {"template": "turquoise", "title": _text(_title(result))},
            "body": {"elements": elements}}


def fallback_answer(answer, quotes, options):
    if quotes:
        answer += "\n\n年报原文 · 节选\n" + "\n".join(f"[{n}] {quote}" for n, quote in quotes.items())
    if options:
        answer += "\n\n猜你想问（回复序号）\n" + "\n".join(
            f"{i} {o['label']}" for i, o in enumerate(options, 1))
    return answer
