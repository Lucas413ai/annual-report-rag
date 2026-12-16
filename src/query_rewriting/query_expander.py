"""
Query Expansion（查询扩展）
=============================
提取关键词 + 同义词补充，增强 BM25 匹配效果。

原理：
- BM25 靠关键词精确匹配，如果查询和文档用词不同就匹配不上
- 例如用户问"赚了多少钱"，年报里写的是"净利润"/"归母净利润"
- Query Expansion 把同义词/相关词补充到查询中
- 这样 BM25 就能匹配到更多相关文档

与 HyDE / Multi-Query 的区别：
- HyDE: 生成一段假设文档（给稠密检索用）
- Multi-Query: 改写成多个完整问题（给混合检索用）
- Query Expansion: 补充关键词（主要给 BM25 用）
"""

from openai import OpenAI

from src.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
)


class QueryExpander:
    """查询关键词扩展器

    用 LLM 提取关键词并补充同义词，增强 BM25 检索效果。
    """

    def __init__(self, lang: str = "zh"):
        """初始化 DeepSeek 客户端

        参数:
            lang: 中文年报检索参数，支持 "zh"
        """
        if lang != "zh":
            raise ValueError("中文年报查询改写仅支持 lang='zh'。")
        self.client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )
        self.model = DEEPSEEK_MODEL

    def expand(self, query: str) -> str:
        """
        对查询做关键词扩展。

        参数:
            query: 用户原始问题

        返回:
            扩展后的查询文本（原始问题 + 补充的关键词）
        """
        prompt = f"""请从以下问题中提取关键术语，并补充在企业年报中可能出现的同义词或相关表述。

要求：
1. 提取 3-5 个核心关键词
2. 每个关键词补充 1-2 个年报中的同义表述
3. 输出格式：直接输出关键词，用空格分隔，不要解释

问题：{query}

关键词："""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,  # 关键词提取要稳定
                max_tokens=150,
            )
            keywords = response.choices[0].message.content.strip()

            # 把原始问题和扩展关键词拼在一起
            expanded = f"{query} {keywords}"
            return expanded

        except Exception as e:
            print(f"[QueryExpander] API 调用失败: {e}，使用原始查询")
            return query
