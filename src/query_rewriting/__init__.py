"""
Query 改写模块
===============
包含 HyDE（假设文档嵌入）、Multi-Query（多问题扩展）和 Query Expansion（关键词扩展）。

使用方式：
    from src.query_rewriting import HyDERewriter, MultiQueryRewriter, QueryExpander

    hyde = HyDERewriter()
    hypothetical_doc = hyde.rewrite("德明利2024年营收")

    mq = MultiQueryRewriter()
    queries = mq.rewrite("德明利的研发实力怎么样？")

    expander = QueryExpander()
    expanded = expander.expand("德明利的营收")
"""

from src.query_rewriting.hyde import HyDERewriter
from src.query_rewriting.multi_query import MultiQueryRewriter
from src.query_rewriting.query_expander import QueryExpander
