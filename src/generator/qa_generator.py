"""
QA 答案生成器（QA Generator）—— Phase 7 核心模块
==================================================
把 Rerank 后的高质量父块上下文 + 用户问题，交给 DeepSeek 生成带引用标注的答案。

RAG 管道走到这里时，已经完成了：
  检索 → 融合 → Small-to-Big 扩展 → Rerank 精排
剩下的就是把 ~8 个最相关的父块拼成 Prompt，让 LLM 基于它们回答。

设计要点（面试可以展开讲）：
1. 强制"只用上下文回答"——把上下文编号 [1][2]... 注入 Prompt，要求 LLM 标注引用，
   这是 RAG 抑制幻觉的核心手段。
2. 上下文不足时回答 N/A——宁可不答，也不编造（防幻觉，评测里 N/A 正确率是加分项）。
3. 结构化输出——让 LLM 先输出【答案】再输出【引用】，用正则解析，
   比让 LLM 直接吐 JSON 更鲁棒（LLM 偶尔会破坏 JSON 格式）。
4. 解析失败自动降级重试——如果 LLM 没按格式输出，把错误反馈给它让它重答一次。
5. 显存/API 容错——带指数退避重试，应对 DeepSeek 限流（429）和偶发网络错误。
"""

import re
import time
import logging
from typing import Optional

from openai import APIConnectionError, APIStatusError, OpenAI
from urllib.parse import urlsplit

from src.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)

logger = logging.getLogger(__name__)


# ============================================================
# Prompt 模板
# ============================================================
# 这是整个生成环节最关键的部分，Prompt 质量直接决定答案质量。
SYSTEM_PROMPT = """你是一个严谨的企业年报问答助手。你必须**严格只依据**下方【参考资料】回答问题，禁止使用任何外部知识或编造信息。

规则：
1. 只使用【参考资料】中明确出现的信息作答。
2. 如果参考资料不足以回答问题，答案写 N/A，不要猜测、不要编造。
3. 答案要简洁、准确、直接：
   - 数值类问题：给出具体数字（含单位，如"15.6亿元"或"1,560,000,000元"）
   - 名称类问题：只返回姓名，不加头衔/职务（如只写"张三"，不写"董事长张三"）
   - 是否类问题：回答"是"或"否"
   - 多个名称/项目：用逗号分隔列出，每个名称只写纯姓名不加头衔
4. 引用标注规则（极其重要，宁缺毋滥）：
   - 常规问题标注最直接的资料编号，例如 [1]。需要合并两处信息时分别引用。
     跨公司比较须按本题的公司范围逐家引用。
   - 【摘要页优先铁律】：问营业收入、净利润、总资产、财务指标等数字时，
     如果资料里既有"主要会计数据和财务指标"摘要（通常在报告前部，含"主要会计数据"
     "营业收入""归属于上市公司股东的净利润""总资产"等字样的小节），又有后部的
     "合并利润表/资产负债表/审计报告"详细报表，必须引用【摘要那一节】，
     不要引用后面的详细报表。摘要节才是这些数据的权威披露位置。
   - 问人名（董事长、总经理等）时：
     权威来源是"董事、监事、高级管理人员情况"章节中的【在任人员表格】
     （通常有"| 姓名 | 职务 |"或"姓名、担任的职务"这类结构）。
     不要引用"控股股东及实际控制人"章节（那里虽然可能提到人名，
     但披露的是股权关系而非职务任命），也不要引用个人履历段落
     （"XXX先生，1980年出生..."）。
   - 如果问题同时问两个人（如"董事长和总经理分别是谁"），
     且两人的信息出现在不同资料中，必须分别标注两个引用编号。
5. 严格按照下面的输出格式，不要输出任何多余内容：

【答案】<你的答案>[引用编号]
【引用】<答案直接依据的资料编号，用逗号分隔，如 1,2>"""


# 单个上下文块的最大长度（字符）。
MAX_CONTEXT_CHARS = 15000

# 引用数量硬上限：评测里每条错误引用扣 0.1，引用越多越容易踩雷。
# 设成 2：既能覆盖跨页父块（1 个父块可能展开成 2 页），又能兜住
# LLM 偶尔标注 3~5 条引用的情况。配合 prompt 里"只引 1 条"的指导，
# 正常情况下 LLM 本来就只标 1 条，这个上限只是最后的保险。
MAX_REFERENCES = 2


# ============================================================
# 数字解粘连（De-clumping）—— 财务表格文本修复
# ============================================================
# 背景：部分财务表格没有可识别的边框，
# PyMuPDF 的 find_tables() 默认靠线条识别，识别不到 → 表格退化成纯文本，
# 同一行的多个数字单元格被首尾焊死，例如：
#     "￥0.92￥0.90￥0.56"  →  应为 "￥0.92 ￥0.90 ￥0.56"
#     "4.20 %2.87 %"     →  应为 "4.20 % 2.87 %"
#     "306.7189.3181.2"  →  应为 "306.7 189.3 181.2"
# LLM 看到焊死的数字读不出答案，会误判为 N/A。
#
# 这个函数在【喂给 LLM 之前】把焊死的数字切开。
# 关键约束：必须保守——绝不破坏本来就正常的数字（62% 的块是正常的）。
# 因此只处理三类"绝对不会出现在正常单个数字里"的形态：
#   1. 一个数字紧跟 ￥（新金额起点）
#   2. 一个 % 紧跟数字（新百分比起点）
#   3. 含 ≥2 个小数点的纯数字串（正常数字永远只有 1 个小数点）

# 形态1：数字后紧跟 ￥，如 "￥0.92￥0.90" 中第二个 ￥ 前的 "2"
_CLUMP_CURRENCY = re.compile(r'(\d)([¥￥$])')
# 形态2：% 后紧跟数字，如 "4.20 %2.87" 中的 "%2"
_CLUMP_PERCENT = re.compile(r'(%)\s*(\d)')
# 形态3：含至少 2 个小数点的纯数字串（一定是多个数字粘连）
_CLUMP_MULTI_DOT = re.compile(r'(?<![\w.])(\d+(?:\.\d+){2,})(?![\w.])')


def _split_multi_dot(run: str) -> str:
    """把含多个小数点的粘连数字串切开，如 "306.7189.3181.2" → "306.7 189.3 181.2"。

    思路：同一列的财务数字小数位数通常一致。依次尝试小数位 d=1、d=2，
    用 r``\\d+\\.\\d{d}`` 贪婪地一段段"啃"，若能【完整啃完】整个串且得到 ≥2 个数字，
    就采用该切法。啃不完说明小数位假设不对，换下一个 d。

    例：
      "306.7189.3181.2" d=1 → 306.7 | 189.3 | 181.2 ✓（完整啃完）
      "1.590.980.94"    d=1 啃不完 → d=2 → 1.59 | 0.98 | 0.94 ✓
    """
    for d in (1, 2):
        parts = []
        rest = run
        pattern = re.compile(rf'^(\d+\.\d{{{d}}})')  # \d+\.\d{d}
        while rest:
            m = pattern.match(rest)
            if not m:
                break
            parts.append(m.group(1))
            rest = rest[m.end():]
        # 完整啃完 + 至少切出 2 个数字，才认为是成功切分
        if not rest and len(parts) >= 2:
            return ' '.join(parts)
    # 切不动就原样返回（保守：宁可不动，也不破坏）
    return run


def declump_numbers(text: str) -> str:
    """对上下文文本做数字解粘连，让 LLM 能正确读出表格数字。

    只对"绝不可能是正常单个数字"的形态动手，因此对正常文本零副作用。
    """
    if not text:
        return text
    # 形态3 先处理（用函数替换，逐个切开多小数点串）
    text = _CLUMP_MULTI_DOT.sub(lambda m: _split_multi_dot(m.group(1)), text)
    # 形态1：数字后补空格再接 ￥
    text = _CLUMP_CURRENCY.sub(r'\1 \2', text)
    # 形态2：% 与后面的数字之间补空格
    text = _CLUMP_PERCENT.sub(r'\1 \2', text)
    return text


class QAGenerator:
    """基于 DeepSeek 的 RAG 答案生成器

    用法：
        generator = QAGenerator()
        result = generator.generate(
            query="德明利2024年营业收入是多少？",
            parent_contexts=[...],   # Rerank 后的父块列表
        )
        print(result["answer"])        # "15.6亿元[1]"
        print(result["references"])    # [{"pdf_sha1": "...", "page_index": 0}, ...]
    """

    def __init__(
        self,
        model: str = None,
        temperature: float = None,
        max_tokens: int = None,
        max_retries: int = 3,
        lang: str = "zh",
        thinking: bool = False,
    ):
        """
        初始化生成器。

        参数:
            model: 模型名（默认从 config 读 DEEPSEEK_MODEL）
            temperature: 生成温度（默认 0.1，低温度让答案更确定、更少幻觉）
            max_tokens: 最大生成 token 数
            max_retries: API 调用失败时的最大重试次数
            lang: 中文年报生成参数，支持 "zh"
            thinking: 是否开启 DeepSeek 思考模式（默认 False）。
                      开启后模型会先输出推理链再给答案，引用判断更精准，
                      但 token 消耗约增加 5~8 倍、速度变慢。
                      适合对引用准确率要求高、且不在乎成本的场景。
        """
        if lang != "zh":
            raise ValueError("中文年报答案生成仅支持 lang='zh'。")
        # 检查 API Key，缺失时给出明确报错（而不是让 OpenAI 客户端抛一个难懂的错）
        if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "your_api_key_here":
            raise ValueError(
                "未配置 DEEPSEEK_API_KEY！请在项目根目录的 .env 文件中设置。\n"
                "获取地址：https://platform.deepseek.com/api_keys"
            )

        self.model = model or DEEPSEEK_MODEL
        self.temperature = temperature if temperature is not None else LLM_TEMPERATURE
        self.max_tokens = max_tokens or LLM_MAX_TOKENS
        self.max_retries = max_retries
        self.lang = lang
        self.thinking = thinking
        self.system_prompt = SYSTEM_PROMPT

        # OpenAI 兼容客户端——DeepSeek 的 API 格式与 OpenAI 完全一致，
        # 所以直接用 openai 库，只需把 base_url 指向 DeepSeek 即可。
        # ★ timeout=60：单次请求最多等 60 秒。没有它时，DeepSeek 偶发"挂起"
        #   （不报错也不返回）会让整个评测无限卡死（曾一题卡 7 分钟+）。
        #   设了超时后，挂起会变成异常 → 走下面的指数退避重试，不会再卡死。
        self.client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            timeout=60.0,
            max_retries=0,
        )

        logger.info(
            f"[QAGenerator] 初始化完成 (model={self.model}, "
            f"temp={self.temperature}, max_tokens={self.max_tokens}, "
            f"lang={lang}, thinking={thinking})"
        )

    # ──────────────────────────────────────────────
    # 对外主接口
    # ──────────────────────────────────────────────

    def generate(
        self, query: str, parent_contexts: list[dict], *, comparison_companies: list[str] | tuple = (),
    ) -> dict:
        """
        基于检索到的父块上下文生成答案。

        参数:
            query: 用户问题
            parent_contexts: Rerank 后的父块列表，每条至少包含：
                - text: 父块文本
                - file_sha1: 来源 PDF 的 SHA1（用于引用）
                - page_nums: 来源页码列表（用于引用）
                - company: 公司名（可选，用于展示）

        返回:
            {
                "answer": str,            # 答案正文（含 [n] 引用标记，或 "N/A"）
                "value": str,             # 去掉引用标记的纯答案（供评测对比）
                "cited_indices": list,    # 答案实际引用的上下文编号（1-based）
                "references": list[dict], # 引用来源 [{pdf_sha1, page_index, company}]
                "prompt": str,            # 实际发给 LLM 的 Prompt（调试用）
                "raw_response": str,      # LLM 原始返回（调试用）
                "usage": dict,            # token 用量
                "num_contexts": int,      # 使用的上下文数量
                "timing": float,          # 生成耗时（秒）
            }
        """
        start = time.time()

        # 空上下文 → 直接返回 N/A，不浪费 API 调用
        if not parent_contexts:
            logger.warning("[QAGenerator] 没有可用上下文，返回 N/A")
            return self._empty_result(query, "上下文为空")

        # ── Step 1: 构建 Prompt ──
        prompt = self._build_prompt(query, parent_contexts)
        if comparison_companies:
            names = "、".join(comparison_companies)
            prompt += (
                f"\n本题引用规则：分别核对 {names} 的对应报告期与指标。"
                f"逐家引用原文，每家优先给出一条资料编号，本题最多 {len(comparison_companies)} 条。"
                "某一家缺少对应证据时，返回 N/A。"
            )

        # ── Step 2: 调用 LLM（失败自动重试一次）──
        raw_response, usage = self._call_llm(prompt)

        # ── Step 3: 解析答案 + 引用编号 ──
        answer, cited_indices = self._parse_response(raw_response)

        # 解析失败（LLM 没按格式输出）→ 把错误反馈给它，要求重答
        if answer is None:
            logger.warning("[QAGenerator] 首次解析失败，要求 LLM 按格式重答")
            retry_prompt = (
                prompt
                + "\n\n注意：你上一次的回答没有遵循格式。请严格只输出两行：\n"
                + "【答案】<答案>[引用编号]\n【引用】<编号>"
            )
            raw_response, usage2 = self._call_llm(retry_prompt)
            # 合并两次 token 用量
            usage = self._merge_usage(usage, usage2)
            answer, cited_indices = self._parse_response(raw_response)

        invalid_response = answer is None
        if answer is None:
            logger.error("[QAGenerator] 二次解析仍失败")
            answer = "N/A"
            cited_indices = []

        # ── Step 4: 把引用编号映射成具体的 PDF 引用（SHA1 + 页码）──
        limit = len(comparison_companies) if comparison_companies else MAX_REFERENCES
        references = self._build_references(cited_indices, parent_contexts, limit)

        # ── Step 4.5: N/A 答案强制清空引用 ──
        # 评分规则：N/A 题的标准引用池通常为空，引用任何上下文都会扣分。
        # LLM 答 N/A 时仍可能"好心"引用一堆无关上下文 → 每条错误引用扣 0.1。
        # 代码层面强制清空，比指望 Prompt 约束更可靠。
        value = self._strip_citations(answer).strip()
        if not references or value.lower() in ("", "n/a", "na"):
            answer = "N/A"
            references = []
            cited_indices = []
        else:
            cited_indices = list(dict.fromkeys(ref["cited_index"] for ref in references))
            answer = value + "".join(f"[{idx}]" for idx in cited_indices)

        elapsed = time.time() - start
        logger.info(
            f"[QAGenerator] 生成完成: 答案='{answer[:60]}', "
            f"引用={cited_indices}, 耗时 {elapsed:.1f}s"
        )

        return {
            "answer": answer,
            "value": self._strip_citations(answer),
            "status": "error" if invalid_response else ("answered" if references else "insufficient_evidence"),
            "reason": "invalid_model_response" if invalid_response else "",
            "cited_indices": cited_indices,
            "references": references,
            "prompt": prompt,
            "raw_response": raw_response,
            "usage": usage,
            "num_contexts": len(parent_contexts),
            "timing": elapsed,
        }

    # ──────────────────────────────────────────────
    # Prompt 构建
    # ──────────────────────────────────────────────

    def _build_prompt(self, query: str, parent_contexts: list[dict]) -> str:
        """把父块上下文编号拼接进 Prompt。

        每个父块前加 [1] [2] ... 编号，让 LLM 能用编号引用，
        我们再用编号反查 SHA1/页码。
        """
        parts = [self.system_prompt, "\n\n【参考资料】"]

        for i, p in enumerate(parent_contexts, start=1):
            text = p.get("text", "").strip()
            # 分开 PDF 抽取时被粘连的数字（如 "￥0.92￥0.90"），
            # 喂给 LLM 前先切开，否则 LLM 读不出数字会误判 N/A。
            # 只处理绝不可能是正常数字的形态，对正常文本无副作用。
            text = declump_numbers(text)
            # 截断超长块，防止 Prompt 过大
            if len(text) > MAX_CONTEXT_CHARS:
                text = text[:MAX_CONTEXT_CHARS] + "……（已截断）"
            company = p.get("company", "")
            pages = p.get("page_nums", [])
            # 来源信息一并给出，方便 LLM 理解上下文归属
            parts.append(
                f"\n[{i}] (来源：{company}，页码 {pages})\n{text}"
            )

        parts.append(f"\n\n【问题】{query}")
        parts.append("\n请严格按格式作答：")

        return "\n".join(parts)

    # ──────────────────────────────────────────────
    # LLM 调用（带重试）
    # ──────────────────────────────────────────────

    def _call_llm(self, prompt: str) -> tuple[str, dict]:
        """调用 DeepSeek API，带指数退避重试。

        返回:
            (raw_text, usage_dict)
        """
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                api_kwargs = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": max(self.max_tokens * 4, 8192) if self.thinking else self.max_tokens,
                }
                if not self.thinking:
                    api_kwargs["temperature"] = self.temperature
                if urlsplit(DEEPSEEK_BASE_URL).hostname == "api.deepseek.com":
                    api_kwargs["extra_body"] = {
                        "thinking": {"type": "enabled" if self.thinking else "disabled"}
                    }

                response = self.client.chat.completions.create(**api_kwargs)
                # 最终答案始终在 content 字段（思考模式的推理链在 reasoning_content，
                # 不参与答案解析，因此这里取 content 对两种模式都正确）。
                raw = (response.choices[0].message.content or "").strip()
                usage = {
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                    "total_tokens": getattr(response.usage, "total_tokens", 0),
                }
                return raw, usage

            except (APIConnectionError, APIStatusError) as error:
                last_error = error
                if isinstance(error, APIStatusError) and error.status_code not in (408, 429) and error.status_code < 500:
                    raise
                if attempt < self.max_retries:
                    logger.warning("模型请求暂时失败（第 %s 次），准备重试", attempt)
                    time.sleep(min(2 ** attempt, 8))

        raise RuntimeError(f"模型服务在 {self.max_retries} 次尝试后仍不可用") from last_error

    # ──────────────────────────────────────────────
    # 响应解析
    # ──────────────────────────────────────────────

    def _parse_response(self, raw: str) -> tuple[Optional[str], list[int]]:
        """从 LLM 返回中解析出【答案】和【引用】编号。

        期望格式：
            【答案】15.6亿元[1][3]
            【引用】1,3

        返回:
            (answer_text, cited_indices)
            解析失败时 answer_text 为 None。
        """
        # 匹配【答案】后面直到行尾（或直到【引用】之前）的内容
        answer_match = re.search(r"【答案】\s*(.+?)(?:\n|【引用】|$)", raw, re.S)
        if not answer_match:
            return None, []

        answer = answer_match.group(1).strip()

        # 优先从【引用】行取编号（更可靠），格式如 "1,3" 或 "1、3"
        cited = []
        cite_match = re.search(r"【引用】\s*([0-9,，、\s]+)", raw)
        if cite_match:
            cited = self._extract_indices(cite_match.group(1))

        # 如果【引用】行缺失或解析不出，退而从答案里的 [n] 标记提取
        if not cited:
            cited = self._extract_indices(answer)

        # 去重 + 排序
        cited = sorted(set(cited))

        return answer, cited

    @staticmethod
    def _extract_indices(text: str) -> list[int]:
        """从一段文本里提取所有 [数字] 形式的引用编号。

        支持 "1,3" / "1、3" / "[1][3]" / "[1,3]" 等多种写法。
        """
        # 先抓 [n] 形式
        bracket = re.findall(r"\[(\d+)\]", text)
        if bracket:
            return [int(x) for x in bracket]
        # 再抓纯数字（逗号/顿号/空格分隔）
        nums = re.findall(r"\d+", text)
        return [int(x) for x in nums]

    @staticmethod
    def _strip_citations(answer: str) -> str:
        """去掉答案里的引用/占位标记，得到纯答案文本（供评测对比用）。

        除了标准的 [1][2] 引用编号，还要防御性地剥掉 Prompt 占位符泄漏：
        LLM 有时会把模板里的 [citation] 当成字面量抄进答案，或填成
        [citation:8]、[ref] 等。这些都不是答案的一部分，必须剥掉，
        否则像 "Holley Inc.[citation:8]" 会被误判为答错。
        """
        # 1) 剥标准引用编号 [1] [2,3]
        answer = re.sub(r"\[\d+(?:\s*[,，]\s*\d+)*\]", "", answer)
        # 2) 剥占位符/标记泄漏：[citation] [citation:8] [ref] [source] [n] 等
        #    特征：方括号内是非纯数字内容（字母、冒号等）
        answer = re.sub(r"\[[^\]\d][^\]]*\]", "", answer)
        return answer.strip()

    # ──────────────────────────────────────────────
    # 引用来源构建
    # ──────────────────────────────────────────────

    def _build_references(
        self, cited_indices: list[int], parent_contexts: list[dict], max_references: int = MAX_REFERENCES,
    ) -> list[dict]:
        """把引用编号（1-based）映射成具体的 PDF 引用信息。

        返回格式对齐 Enterprise RAG Challenge 的 SourceReference：
            {pdf_sha1, page_index}，并额外附带 company/page_nums 方便展示。

        ★ 精准引用（P1 修复：跨页父块只引数据实际所在页）：
          父块可能跨多页（如 [12, 13]），但数据往往只在其中一页。
          优先用 hit_children 里命中子块的 page_nums（精确到子块所在页），
          只有当 hit_children 没有页码信息时才 fallback 到父块的全部页。
          这避免了"父块跨2页 → 引了2页 → 多引扣分"的问题。

        ★ 引用数量控制（针对中文评测 ref 偏低的修复）：
          评测规则里，每条"错误引用"扣 0.1。LLM 偶尔会标注 3~5 条引用，
          多出来的大多是噪声页，白白扣分。这里设一个硬上限 MAX_REFERENCES，
          超出部分直接截断（保留排在前面的、即 LLM 最先标注的、通常更相关）。
        """
        available = []
        for idx in dict.fromkeys(cited_indices):
            if not 1 <= idx <= len(parent_contexts):
                continue
            parent = parent_contexts[idx - 1]
            digest = parent.get("file_sha1", "")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", digest):
                continue
            pages = self._extract_hit_pages(parent) or parent.get("page_nums") or []
            for order, page in enumerate(pages):
                if type(page) is int and page >= 0:
                    available.append((order, idx, digest.lower(), page, parent.get("company", "")))

        seen = set()
        result = []
        for _, idx, digest, page, company in sorted(available, key=lambda row: row[0]):
            if (digest, page) in seen:
                continue
            seen.add((digest, page))
            result.append({
                "pdf_sha1": digest, "page_index": page, "company": company, "cited_index": idx,
            })
            if len(result) == max_references:
                break
        return result

    @staticmethod
    def _extract_hit_pages(parent_block: dict) -> list[int]:
        """从父块的 hit_children 中提取"最佳证据页"的页码。

        策略（方案C：跨页父块精准引用，避免铺开多页引错）：
        hit_children 在 context_expander 里已按 rrf_score 降序排列，
        取分数最高的那个命中子块的 page_nums 作为引用页——
        它才是检索阶段认为最直接命中问题的那一段。

        为什么不只取首页/单页：一个子块本身可能就跨 2 页（如表格被分页），
        它的 page_nums 可能是 [12,13]。我们信任"最高分子块的页码集合"，
        而不是再强行压缩成单页——那样可能丢掉表格真正所在的后一页。

        如果 hit_children 为空或没有 page_nums 信息，返回空列表（触发 fallback
        到父块全部页）。
        """
        hit_children = parent_block.get("hit_children", [])
        if not hit_children:
            return []

        # 取分数最高的命中子块（列表已降序，第一个即最佳）
        for child in hit_children:
            child_pages = child.get("page_nums", [])
            if child_pages:
                return sorted(child_pages)

        return []

    # ──────────────────────────────────────────────
    # 辅助方法
    # ──────────────────────────────────────────────

    def _empty_result(self, query: str, reason: str) -> dict:
        """构造一个 N/A 结果（上下文为空时使用）。"""
        return {
            "answer": "N/A",
            "value": "N/A",
            "cited_indices": [],
            "references": [],
            "prompt": "",
            "raw_response": reason,
            "usage": {},
            "num_contexts": 0,
            "timing": 0.0,
        }

    @staticmethod
    def _merge_usage(u1: dict, u2: dict) -> dict:
        """合并两次 API 调用的 token 用量。"""
        return {
            k: u1.get(k, 0) + u2.get(k, 0)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        }

    # ──────────────────────────────────────────────
    # 展示辅助（面试演示用）
    # ──────────────────────────────────────────────

    @staticmethod
    def format_result(result: dict) -> str:
        """把生成结果格式化成易读文本，方便命令行查看和面试演示。"""
        lines = []
        lines.append("=" * 60)
        lines.append(f"问题：{result.get('query', '')}")
        lines.append("-" * 60)
        lines.append(f"答案：{result['answer']}")
        lines.append(f"纯答案（去引用）：{result['value']}")
        lines.append(f"引用编号：{result['cited_indices']}")

        refs = result.get("references", [])
        if refs:
            lines.append("引用来源：")
            for r in refs:
                lines.append(
                    f"  - {r['company']} | PDF SHA1: {r['pdf_sha1'][:12]}... "
                    f"| 第 {r['page_index']} 页"
                )
        else:
            lines.append("引用来源：无")

        usage = result.get("usage", {})
        if usage:
            lines.append(f"Token 用量：{usage.get('total_tokens', 0)} "
                         f"(prompt {usage.get('prompt_tokens', 0)} "
                         f"+ completion {usage.get('completion_tokens', 0)})")
        lines.append(f"生成耗时：{result.get('timing', 0):.1f}s")
        lines.append("=" * 60)
        return "\n".join(lines)
