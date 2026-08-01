"""
HyDE（Hypothetical Document Embedding）查询改写
================================================
用 LLM 生成一段"假设的理想答案"，用这段假设文档去检索。

原理：
- 用户的问题通常很短（如"德明利2024年营收多少？"）
- 但知识库中的答案是一大段完整的文字
- 直接用短问题做 embedding，和长文档的向量距离可能不够近
- HyDE 的思路：先让 LLM "假装回答"这个问题，生成一段假设答案
- 用这段假设答案（和真实答案格式/长度接近）去做向量检索
- 效果往往比直接用问题检索好

示例：
  原始问题: "德明利2024年营业收入是多少？"
  HyDE 生成: "德明利2024年实现营业收入约15.6亿元，同比增长42.3%，
              其中主营业务收入占比95%以上..."
  → 用这段话去检索，更容易命中年报中的营收段落

注意：
- HyDE 生成的内容可能是错的（LLM 在"猜"），但没关系
- 我们只用它的向量去检索，不把它当答案
- 检索到的真实文档才是最终答案的来源
"""

from openai import OpenAI

from src.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    LLM_TEMPERATURE,
)


class HyDERewriter:
    """HyDE 查询改写器

    调用 DeepSeek API 生成假设文档，用于替代原始查询做检索。
    """

    def __init__(self, lang: str = "zh"):
        """初始化 DeepSeek 客户端

        参数:
            lang: 语言，"zh"=中文 Prompt，"en"=英文 Prompt。
                  必须与知识库语言一致——否则生成的假设文档语言和索引不匹配，
                  向量检索会被严重污染（例如英文库里塞进一段中文假设文档）。
        """
        self.client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )
        self.model = DEEPSEEK_MODEL
        self.lang = lang

    def rewrite(self, query: str) -> str:
        """
        对一条查询生成 HyDE 假设文档。

        参数:
            query: 用户原始问题

        返回:
            假设文档文本（一段"假装是答案"的文字）
        """
        # 根据知识库语言选择 Prompt（假设文档语言必须和索引语言一致）
        if self.lang == "en":
            prompt = self._build_prompt_en(query)
        else:
            prompt = self._build_prompt_zh(query)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,  # HyDE 需要一定创造性，温度稍高
                max_tokens=300,
            )
            hypothetical_doc = response.choices[0].message.content.strip()
            return hypothetical_doc

        except Exception as e:
            # 如果 API 调用失败，退回到原始查询（不能因为改写失败就整个检索挂掉）
            print(f"[HyDE] API 调用失败: {e}，使用原始查询")
            return query

    def _build_prompt_zh(self, query: str) -> str:
        """中文 HyDE Prompt（用于中文年报知识库）。"""
        # 提示词设计要点：
        # 1. 让 LLM 扮演"年报撰写者"，生成一段看起来像年报内容的文字
        # 2. 不要求准确性（反正是假设的），只要求格式和用词像真实年报
        # 3. 限制长度，不要太长（200字左右就够做 embedding 了）
        return f"""你是一位上市公司年报撰写专家。请根据以下问题，写一段看起来像年报原文的回答。

要求：
1. 语气和格式要像真实的年度报告（使用"报告期内"、"同比"、"万元/亿元"等年报用语）
2. 可以编造具体数字，不需要真实，但要合理
3. 长度控制在 100-200 字
4. 直接输出这段文字，不要加任何前缀、解释或标注

问题：{query}

年报原文片段："""

    def _build_prompt_en(self, query: str) -> str:
        """英文 HyDE Prompt（用于英文年报知识库）。

        关键：生成的假设文档必须是英文，且用词贴近英文年报的表达习惯
        （如 "During the fiscal year", "year-over-year", "USD/million" 等），
        这样它的向量才能和英文索引中的真实段落靠近。
        """
        return f"""You are an annual-report writing expert for a publicly listed company. Based on the question below, write a passage that reads like verbatim annual-report text.

Requirements:
1. Tone and format must resemble a real annual report (use phrases like "During the fiscal year", "year-over-year", "in millions of USD", etc.)
2. You may invent specific figures; they need not be real, but should be plausible
3. Keep it to 80-150 words
4. Output ONLY the passage, with no prefix, explanation, or label

Question: {query}

Annual report excerpt:"""
