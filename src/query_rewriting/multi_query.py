"""
Multi-Query 查询扩展
======================
把用户的一个问题拆解成多个角度的子问题，分别检索后聚合。

原理：
- 用户的问题可能只从一个角度提问
- 但答案可能散落在年报的不同位置、用不同措辞表达
- Multi-Query 让 LLM 从多个角度重新表述问题
- 每个角度的查询分别检索，结果合并去重

示例：
  原始问题: "德明利的研发实力怎么样？"
  Multi-Query 生成:
    1. "德明利2024年研发投入金额和研发费用率是多少？"
    2. "德明利有多少研发人员？专利数量？"
    3. "德明利在核心技术方面有哪些竞争优势？"
  → 三个查询分别检索，能覆盖更多相关段落
"""

from openai import OpenAI

from src.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
)


class MultiQueryRewriter:
    """Multi-Query 查询扩展器

    调用 DeepSeek 将用户问题改写为多个角度的子问题。
    """

    def __init__(self, num_queries: int = 3, lang: str = "zh"):
        """
        初始化。

        参数:
            num_queries: 生成多少条改写查询（默认3条，加上原始问题共4条）
            lang: 语言，"zh"=中文 Prompt，"en"=英文 Prompt。
                  必须与知识库语言一致——改写出的子查询要能匹配索引中的原文用词，
                  英文索引里出现的是英文表述，用中文改写反而检索不到。
        """
        self.client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )
        self.model = DEEPSEEK_MODEL
        self.num_queries = num_queries
        self.lang = lang

    def rewrite(self, query: str) -> list[str]:
        """
        将一条查询扩展为多条子查询。

        参数:
            query: 用户原始问题

        返回:
            查询列表（包含原始问题 + 改写后的子问题）
            如: ["原始问题", "子问题1", "子问题2", "子问题3"]
        """
        if self.lang == "en":
            prompt = f"""You are an information-retrieval expert. Rephrase the following question from {self.num_queries} different angles so that more complete information can be retrieved from an annual-report knowledge base.

Requirements:
1. Each rephrasing keeps the same meaning as the original, but uses different wording or a different angle
2. You may focus on different aspects (e.g. figures, reasons, comparisons, trends)
3. Rephrasings should be specific and suitable for searching annual reports (use common annual-report terminology)
4. Output one rephrasing per line, no numbering, no prefix or explanation
5. Write all rephrasings in English

Original question: {query}

Rephrasings:"""
        else:
            prompt = f"""你是一位信息检索专家。请将以下问题从 {self.num_queries} 个不同角度重新表述，以便在企业年报知识库中检索到更全面的信息。

要求：
1. 每个改写都要保持与原始问题相同的语义，但用不同的措辞或角度
2. 可以聚焦于问题的不同方面（如数字、原因、对比、趋势等）
3. 改写要具体，适合在年报中搜索（使用年报常见术语）
4. 每行输出一条改写，不要编号，不要加任何前缀或解释

原始问题：{query}

改写："""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,  # 低温度，改写要稳定可控
                max_tokens=300,
            )
            content = response.choices[0].message.content.strip()

            # 解析：按行分割，过滤空行
            rewritten = [line.strip() for line in content.split("\n") if line.strip()]

            # 去掉可能的编号前缀（如 "1. " "2、" 等）
            import re
            cleaned = []
            for line in rewritten:
                line = re.sub(r"^\d+[\.\、\)\s]+", "", line).strip()
                if line:
                    cleaned.append(line)

            # 原始问题 + 改写后的子问题
            all_queries = [query] + cleaned[:self.num_queries]
            return all_queries

        except Exception as e:
            # API 失败就只用原始查询
            print(f"[MultiQuery] API 调用失败: {e}，使用原始查询")
            return [query]
