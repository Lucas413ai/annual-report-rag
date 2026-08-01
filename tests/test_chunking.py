"""
切片模块测试
============
测试 semantic_chunker 中的纯逻辑函数（不需要 GPU / 模型）。

运行方式：
    python -m pytest tests/test_chunking.py -v
    或
    python tests/test_chunking.py
"""

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中（这样才能 import src.xxx）
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking.semantic_chunker import _table_to_context


# ============================================================
# _table_to_context 测试
# 这是 v3 切片的核心改进：给表格生成轻量检索上下文
# ============================================================

class TestTableToContext:
    """测试表格上下文生成（替代旧版事实句展平）"""

    # 一个典型的年报财务数据表格（Markdown 格式）
    SAMPLE_TABLE = """| 项目 | 2024年 | 2023年 | 本年比上年增减 |
|------|--------|--------|----------------|
| 营业收入（元） | 4,772,546,275.05 | 2,426,000,000.00 | 96.72% |
| 归属于上市公司股东的净利润（元） | 523,000,000.00 | 312,000,000.00 | 67.63% |
| 总资产（元） | 9,804,370,048.80 | 7,200,000,000.00 | 36.17% |"""

    def test_basic_context_contains_company(self):
        """上下文应包含公司名"""
        ctx = _table_to_context(self.SAMPLE_TABLE, company="德明利")
        assert "德明利" in ctx

    def test_basic_context_contains_row_labels(self):
        """上下文应包含行标签关键词（营业收入、净利润、总资产）"""
        ctx = _table_to_context(self.SAMPLE_TABLE, company="德明利")
        assert "营业收入" in ctx
        assert "净利润" in ctx
        assert "总资产" in ctx

    def test_basic_context_contains_column_labels(self):
        """上下文应包含列名关键词（2024年、2023年）"""
        ctx = _table_to_context(self.SAMPLE_TABLE, company="德明利")
        assert "2024" in ctx

    def test_context_with_title(self):
        """带标题的表格，上下文应包含标题"""
        ctx = _table_to_context(
            self.SAMPLE_TABLE,
            company="德明利",
            last_title="主要会计数据和财务指标"
        )
        assert "主要会计数据" in ctx or "财务指标" in ctx

    def test_empty_table_returns_empty(self):
        """空表格应返回空字符串"""
        assert _table_to_context("") == ""
        assert _table_to_context("   ") == ""

    def test_non_table_text_returns_empty(self):
        """非表格文本（没有 | 分隔符）应返回空字符串"""
        ctx = _table_to_context("这是一段普通文本，没有表格结构。")
        assert ctx == ""

    def test_too_few_rows_returns_empty(self):
        """少于3行的表格（表头+分隔线+数据行）应返回空"""
        short = "| A | B |\n|---|---|"
        assert _table_to_context(short) == ""

    def test_context_is_short(self):
        """上下文应该是轻量的（远短于表格本体）"""
        ctx = _table_to_context(self.SAMPLE_TABLE, company="德明利")
        # 上下文应该比表格本体短得多（轻量锚点，不是全文复制）
        assert len(ctx) < len(self.SAMPLE_TABLE)


# ============================================================
# 直接运行时的简单测试
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("切片模块测试")
    print("=" * 60)

    t = TestTableToContext()

    t.test_basic_context_contains_company()
    print("  ✓ 上下文包含公司名")

    t.test_basic_context_contains_row_labels()
    print("  ✓ 上下文包含行标签关键词")

    t.test_basic_context_contains_column_labels()
    print("  ✓ 上下文包含列名关键词")

    t.test_context_with_title()
    print("  ✓ 上下文包含标题")

    t.test_empty_table_returns_empty()
    print("  ✓ 空表格返回空")

    t.test_non_table_text_returns_empty()
    print("  ✓ 非表格文本返回空")

    t.test_too_few_rows_returns_empty()
    print("  ✓ 行数不足返回空")

    t.test_context_is_short()
    print("  ✓ 上下文轻量（短于表格本体）")

    print(f"\n✅ 全部通过！")
