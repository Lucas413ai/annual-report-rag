"""Conversational front-end shared by the Feishu and web entry points."""
from __future__ import annotations

from copy import copy
import logging
import re
from sqlite3 import Error as DatabaseError
from time import perf_counter

from src.config import DATA_DIR
from src.finance.store import FinanceStore
from .agent import MAX_QUERY_CHARS, MISSING, _history_messages
from .finance_intent import Intent, clean, resolve
from .financial_answers import FinancialAnswers
from .answer_style import restyle
from .persona import CHAT_PROMPT, NAME, address, correction, greeting, style_request
from .dialogue import (
    analysis_picker, briefing_question, briefing_target, comparison_plan, contextualize, home, navigation, ticker_query,
)
from .follow_ups import analysis_follow_up, clarification_scope, overview, suggestions
from .tools import InvalidToolArguments

logger = logging.getLogger(__name__)

# Casual free conversation is opt-in by subject. A missed report question
# should be rejected by the evidence loop, not answered from the model's memory.
_CASUAL = re.compile(r"^(?:聊聊天|陪我聊|随便聊|闲聊|讲个笑话|讲个故事|我今天|最近心情|我有点|最近有点|我最近|今天有点|有点累|我好累|心情不好|你今天|你好吗|帮我写一首|你喜欢|今天过得|你觉得|如何学习|怎样学习|什么是(?:回归|机器学习|大模型|rag|react))")
_REPORT_TERM = re.compile(r"公司|报告|年报|盈利|股票|股价|亿元|利润|现金|资产|营收|收入|财报|财务|负债|增长|同比|风险|毛利|净利|投资|预测|经营|20\d\d")
_CATALOG = re.compile(r"(?:你|目前|现在|这里|你们|库里|知识库|收录|支持|能查|都|可以查|有|了|包含|手里|能看到|请问)*(?:哪些|哪几|多少|几)(?:家|份)?(?:企业|公司|年报|报告)(?:的年报|可以查|能查|的数据|的报告)?(?:啊|呢|呀)?|公司列表|年报列表|列出所有公司")
_CONCEPTS = {
    "营业收入": "营业收入是一段期间内经营业务形成的收入，还没扣除成本、费用和税金。想看盈利情况，可以一起查归母净利润。",
    "归母净利润": "归母净利润是合并净利润中归属于母公司股东的部分，已剔除属于少数股东的损益。",
    "净利率": "净利率表示每一元收入对应多少净利润。按合并、归母、扣非归母口径计算，结果可能不同。可以问“晶方科技2025年归母净利率”。",
    "归母净利率": "用归属于母公司股东的净利润除以同期营业收入，再乘以 100%。例如归母净利率为 8%，表示每 100 元收入对应 8 元归母净利润。",
    "扣非净利率": "用扣除非经常性损益后的归母净利润除以同期营业收入，再乘以 100%。与归母净利率一起看，有助于了解非经常性损益的影响。",
    "同比": "同比是和上年相同期间比较。例如 2025 年营收同比，比较的就是 2025 年与 2024 年的营收。基期为正时，增速等于差额除以上年金额。",
}


def plain_history(history, *, conversation=False):
    """Both Gradio content blocks and simple Feishu text form a bounded turn."""
    rows = []
    for msg in (history or [])[-8:]:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(block["text"] for block in content if isinstance(block, dict)
                              and block.get("type") == "text" and isinstance(block.get("text"), str))
        if isinstance(content, str):
            if msg.get("role") == "assistant":
                content = content.split("\n\n---\n", 1)[0]
            rows.append({"role": msg.get("role"), "content": content})
    selected = []
    skip = False
    for row in _history_messages(rows):
        if row["role"] == "user":
            text = row["content"]
            casual = bool(_CASUAL.search(clean(text)) and not _REPORT_TERM.search(text))
            skip = bool(greeting(text) or style_request(text) or casual != conversation)
        if not skip:
            selected.append(row)
    return selected


class AnnualReportAssistant:
    def __init__(self, agent=None, *, store=None, pdf_dir=None, cache_size=512):
        directory = pdf_dir or getattr(agent, "pdf_dir", None) or DATA_DIR
        self.finance = FinancialAnswers(store or FinanceStore(), directory, cache_size=cache_size)
        # Keep the benchmark's original ReAct agent and its tool protocol unchanged.
        self.agent = copy(agent)
        if self.agent:
            self.agent.financial_lookup = self.finance.lookup
            self.agent.repair = True

    def _conversation(self, query, history):
        if self.agent is None:
            return {"answer": "现在是离线模式。你可以直接查年报中的财务指标。", "status": "chat"}
        agent = self.agent
        options = {}
        if agent._deepseek:
            options["extra_body"] = {"thinking": {"type": "disabled"}}
        messages = [{"role": "system", "content": CHAT_PROMPT}, *history[-4:],
                    {"role": "user", "content": query}]
        try:
            reply = agent.client.chat.completions.create(model=agent.model, messages=messages,
                        max_tokens=220, timeout=min(8, agent.timeout), **options)
            content = reply.choices[0].message.content.strip()
            if content:
                return {"answer": content, "status": "chat", "model_calls": 1}
        except Exception as exc:
            logger.warning("Casual conversation unavailable (%s)", type(exc).__name__)
        return {"status": "error", "reason": "model_unavailable", "model_calls": 1}

    def suggestions(self, result):
        if "menu_options" in result:
            return result["menu_options"]
        if result.get("plain_reply"):
            return []
        return suggestions(result, self.finance.companies(), self.finance.available_years,
                           self.finance.can_verify_consolidated)

    def ask(self, query: str, history=None):
        if not isinstance(query, str) or not 0 < len(query.strip()) <= MAX_QUERY_CHARS:
            raise ValueError(f"请提供不超过 {MAX_QUERY_CHARS} 字符的非空问题。")
        start = perf_counter()
        query = correction(address(query.strip()))
        original_history = history
        history = plain_history(original_history)
        agent_query = query
        short = clean(query).strip("。,!?.~")
        result = dict(query=query, value=MISSING, answer=MISSING, status="insufficient_evidence",
                      reason="", references=[], evidence=[], calculations=[], trace=[],
                      cited_indices=[], rounds=0, model_calls=0, tool_calls=0,
                      usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0))

        def done(route, **fields):
            result.update(fields)
            result.update(route=route, total_time=round(perf_counter() - start, 6))
            return result

        response = greeting(query)
        if response == "home":
            try:
                count = len(self.finance.companies())
                if count:
                    return done(**home(count))
            except (OSError, DatabaseError):
                pass
            response = f"你好，我是{NAME}。目前还没有读到可用的中文年报，可以先聊聊财务指标。"
        if response:
            return done("greeting", status="chat", answer=response, plain_reply=True, preserve_context=True)
        for term, explanation in _CONCEPTS.items():
            if short in ("什么是" + term, term + "是什么意思", term + "是什么", term + "是啥"):
                return done("explanation", status="chat", answer=explanation, plain_reply=True,
                            preserve_context=True)
        style = style_request(query)
        if style:
            # Clients that only hold visible messages must re-check the figures.
            # Never accept a number or a citation from a previous chat message.
            previous = next((i for i in reversed(range(len(history))) if history[i]["role"] == "user"), None)
            if previous is not None:
                prior = self.ask(history[previous]["content"], history[:previous])
                rewritten = restyle(prior, style)
                if rewritten:
                    rewritten.update(query=query, total_time=round(perf_counter() - start, 6))
                    return rewritten
                if prior.get("status") in ("clarification", "error", "insufficient_evidence"):
                    return prior
            return done("clarify", status="clarification", answer="你想看哪一项？先告诉我公司和指标，我再帮你解释。")
        try:
            companies = self.finance.companies()
            if companies:
                menu = navigation(short, companies, self.finance, catalog=bool(_CATALOG.fullmatch(short)))
                if menu:
                    return done(**menu)
                picker = analysis_picker(query, history, companies, self.finance)
                if picker:
                    return done(**picker)
            if (_CASUAL.search(short) and not _REPORT_TERM.search(short)
                    and not any(clean(c) in short for c in companies)):
                return done("conversation", plain_reply=True,
                            **self._conversation(query, plain_history(original_history, conversation=True)))
            if companies:
                query, identifier = ticker_query(query, companies, self.finance)
                if identifier:
                    return done("ticker", **identifier)
                query = contextualize(query, history, companies)
                if query != result["query"]:
                    result["resolved_query"] = query
                target = briefing_target(query, history, companies, self.finance)
                if target:
                    name, year = target
                    if not name:
                        return done(**navigation("选择公司做解读", companies, self.finance))
                    if not self.finance.has_full_report(name, year):
                        return done("finance", status="insufficient_evidence", reason="no_full_report",
                                    choice_scope={"companies": (name,), "year": year},
                                    answer=f"目前没有可核验的{name} {year} 年报全文。可以先查看已有的财务表数据。")
                    if self.agent:
                        prompt = briefing_question(name, year)
                        analysis = self.agent.ask(prompt, [])
                        headline = (self.finance.briefing_headline(name, year, analysis)
                                    if analysis["status"] == "answered" else None)
                        explanation = analysis.get("answer", "")
                        # A joint increase in volume and revenue does not imply a price increase.
                        if any(term in explanation for term in ("量价齐升", "量价双升", "量价齐涨", "量价双增")):
                            headline = None
                        if headline and any(r.get("kind") in ("snippet", "page") for r in analysis["references"]):
                            if "主业变化：" in explanation:
                                explanation = explanation[explanation.index("主业变化："):]
                            analysis["answer"] = headline + "\n" + explanation
                            analysis["value"] = analysis["answer"]
                            analysis.update(query=result["query"], resolved_query=f"{name}{year}年经营分析",
                                            history_question=f"{name}{year}年业绩概览", operation="briefing",
                                            choice_scope={"companies": (name,), "year": year})
                            return done("react", **analysis)
                        # If a narrative cannot be verified, the checked quantitative answer is still useful.
                        result["briefing_fallback"] = True
                        result["model_calls"] = analysis.get("model_calls", 0)
                        result["usage"] = analysis.get("usage", result["usage"])
                    query = f"{name}{year}年业绩概览"
                agent_query = analysis_follow_up(query, history, companies) or query
                plan = (comparison_plan(query, history, companies) or overview(query, history, companies)
                        or resolve(query, history, companies))
                if isinstance(plan, str):
                    scope = clarification_scope(query, history, companies, plan)
                    if scope.get("kind"):
                        names = scope["companies"]
                        years_by_company = [self.finance.available_years(n, scope["report_year"]) for n in names]
                        common = set.intersection(*(set(ys) for ys in years_by_company))
                        if not common or scope["year"] and scope["year"] not in common:
                            return done("finance", status="insufficient_evidence", reason="unavailable_period",
                                        answer="当前没有与指定公司、年报版本和年份同时匹配的数据。可以换一个年份查询。",
                                        choice_scope=scope)
                        if not scope["year"] and len({ys[0] for ys in years_by_company}) > 1:
                            scope["year"] = max(common)
                            plan = f"这几家公司最新年报年份不同，先按共同的 {max(common)} 年比较。" + plan
                        if scope["kind"] == "profit" and scope["op"] == "trend":
                            plan = "要看归母净利润还是扣非归母净利润的三年趋势？合并利润表的两期数据不足以覆盖三年。"
                    if "合并利润表" in plan and len(scope.get("companies", ())) == 1:
                        name = scope["companies"][0]
                        years = self.finance.available_years(name)
                        year = scope["year"] or (years[0] if years else None)
                        if year in years and not self.finance.can_verify_consolidated(name, year):
                            plan = f"{name} {year} 年暂未核对到合并净利润。你想查归母净利润，还是扣非归母净利润？"
                    context = query
                    if scope.get("companies") and ("净利率" in plan or "净利润" in plan):
                        period = f"{scope['year']}年" if scope.get("year") else ""
                        edition = f"{scope['report_year']}年报中" if scope.get("report_year") else ""
                        trend = "近三年" if scope.get("op") == "trend" else ""
                        context = "和".join(scope["companies"]) + edition + period + trend + ("净利率" if "净利率" in plan else "净利润")
                    return done("clarify", status="clarification", answer=plan, choice_scope=scope,
                                history_question=context)
                if isinstance(plan, Intent):
                    response = self.finance.run(plan)
                    if response:
                        if result.get("briefing_fallback") and response.get("status") == "answered":
                            response["answer"] += "\n本次没能核实管理层对变化原因的解释，以上仅列财务表可以确认的结果。"
                        response["choice_scope"] = {"companies": plan.companies, "metrics": plan.metrics,
                                                    "year": plan.years[0] - plan.relative if plan.years else None,
                                                    "op": plan.op}
                        if response.get("evidence"):
                            period = response["evidence"][0]["year"]
                            subject = "和".join(plan.companies)
                            metric = {"overview": "业绩概览", "compare": "业绩对比"}.get(plan.op, "、".join(plan.metrics))
                            if plan.op == "trend":
                                metric = "近三年" + metric + "趋势"
                            if plan.op.startswith("yoy"):
                                metric += "同比增加多少元" if plan.op == "yoy_delta" else "同比"
                            edition = f"{plan.report_year}年报中" if plan.report_year else ""
                            response["history_question"] = f"{subject}{edition}{period}年{metric}"
                        return done("finance", **response)
        except (OSError, DatabaseError, InvalidToolArguments, ArithmeticError) as exc:
            logger.warning("Financial data unavailable (%s)", type(exc).__name__)
        if self.agent is not None:
            response = self.agent.ask(agent_query, history)
            if agent_query != query:
                response["resolved_query"] = agent_query
                if response.get("status") == "answered":
                    # The last verified company and reporting period remain usable for another short turn.
                    response["history_question"] = next(m["content"] for m in reversed(history) if m["role"] == "user")
            return done("react", **response)
        return done("unresolved", reason="needs_retrieval",
                    answer="当前财务表没有可核对的完整数据。请核对公司、年份和指标，或启用 ReAct 原文检索。")
