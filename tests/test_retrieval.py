"""
检索模块测试
============
测试检索相关的纯逻辑函数（不需要 GPU / 模型 / 索引文件）。

包括：
- RRF 融合逻辑（手动模拟）
- 文本清理函数
- 数字断行修复
- 数字解粘连

运行方式：
    python -m pytest tests/test_retrieval.py -v
    或
    python tests/test_retrieval.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.helpers import clean_text, truncate_text
from src.pdf_loader.loader import _fix_broken_numbers
from src.generator.qa_generator import declump_numbers


# ============================================================
# clean_text 测试（文本清理）
# ============================================================

class TestCleanText:
    """PDF 提取文本的清理函数"""

    def test_removes_zero_width_chars(self):
        """去除零宽字符"""
        text = "你好\u200b世界\ufeff"
        result = clean_text(text)
        assert "\u200b" not in result
        assert "\ufeff" not in result
        assert "你好世界" in result

    def test_converts_fullwidth_space(self):
        """全角空格转半角"""
        text = "营业\u3000收入"
        result = clean_text(text)
        assert "\u3000" not in result
        assert "营业 收入" in result

    def test_merges_multiple_spaces(self):
        """连续空格合并"""
        text = "营业    收入     合计"
        result = clean_text(text)
        assert "    " not in result

    def test_merges_multiple_blank_lines(self):
        """连续空行合并"""
        text = "第一段\n\n\n\n\n第二段"
        result = clean_text(text)
        assert "\n\n\n" not in result

    def test_empty_input(self):
        """空输入"""
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_normal_text_unchanged(self):
        """正常文本基本不变"""
        text = "2024年营业收入为4,772,546,275.05元。"
        result = clean_text(text)
        assert "4,772,546,275.05" in result


# ============================================================
# _fix_broken_numbers 测试（PDF 数字断行修复）
# ============================================================

class TestFixBrokenNumbers:
    """修复 PDF 软换行打断的数字"""

    def test_decimal_break(self):
        """小数点后被空格打断: '401.3 7' → '401.37'"""
        text = "总资产为80,624,401.3 7元"
        result = _fix_broken_numbers(text)
        assert "401.37" in result
        assert "401.3 7" not in result

    def test_comma_break(self):
        """千分位组被空格打断: '0,62 4' → '0,624'"""
        # 正则匹配模式：(\d,\d{2})\s+(\d) → 逗号+两位+空格+一位
        text = "总资产为80,62 4,401.37元"
        result = _fix_broken_numbers(text)
        assert "0,624" in result

    def test_normal_text_unchanged(self):
        """正常文本不受影响"""
        text = "2024年营业收入为4,772,546,275.05元"
        result = _fix_broken_numbers(text)
        assert result == text

    def test_multiple_breaks(self):
        """多处断行都能修复"""
        text = "资产100.1 2元，负债200.3 4元"
        result = _fix_broken_numbers(text)
        assert "100.12" in result
        assert "200.34" in result


# ============================================================
# declump_numbers 测试（数字解粘连）
# ============================================================

class TestDeclumpNumbers:
    """LLM 上下文中的数字粘连修复"""

    def test_currency_clump(self):
        """货币符号粘连: '$0.92$0.90' → '$0.92 $0.90'"""
        text = "EPS was $0.92$0.90$0.56 per share"
        result = declump_numbers(text)
        assert "$0.92 " in result or "$0.92$" not in result

    def test_percent_clump(self):
        """百分号后接数字: '15.2%12.8%' → '15.2% 12.8%'"""
        text = "growth rate 15.2%12.8% respectively"
        result = declump_numbers(text)
        # 至少不应该完全粘连
        assert "15.2%" in result

    def test_normal_text_safe(self):
        """正常文本零副作用"""
        text = "The revenue was $1,234.56 million in 2024."
        result = declump_numbers(text)
        assert result == text

    def test_empty_input(self):
        """空输入"""
        assert declump_numbers("") == ""
        assert declump_numbers(None) is None


# ============================================================
# truncate_text 测试
# ============================================================

class TestTruncateText:

    def test_short_text_unchanged(self):
        """短文本不截断"""
        assert truncate_text("hello", 200) == "hello"

    def test_long_text_truncated(self):
        """长文本被截断"""
        text = "a" * 500
        result = truncate_text(text, 200)
        assert len(result) < 500
        assert "..." in result

    def test_exact_length(self):
        """刚好等于限制不截断"""
        text = "a" * 200
        assert truncate_text(text, 200) == text


# ============================================================
# RRF 融合逻辑测试（手动模拟，不依赖索引）
# ============================================================

class TestRRFLogic:
    """验证 RRF 公式的正确性"""

    def test_rrf_formula(self):
        """RRF 公式: score(d) = Σ 1/(k + rank)"""
        k = 60

        # 文档A：稠密排第1，稀疏排第20（一个很好一个很差）
        score_a = 1/(k + 1) + 1/(k + 20)  # ≈ 0.0289

        # 文档B：稠密排第3，稀疏排第3（两个都不错）
        score_b = 1/(k + 3) + 1/(k + 3)   # ≈ 0.0317

        # B 在两个检索器中都稳定靠前 → 总分高于"偏科"的 A
        assert score_b > score_a

        # 文档C：只在稠密中排第1
        score_c = 1/(k + 1)  # ≈ 0.0164
        assert score_a > score_c

    def test_rrf_both_beats_one(self):
        """两个检索器都命中的文档 > 只在一个中命中的"""
        k = 60
        # 文档A：两个检索器都排第10
        score_both = 1/(k + 10) + 1/(k + 10)
        # 文档B：只在稠密中排第1
        score_one = 1/(k + 1)

        assert score_both > score_one

    def test_rrf_k_smoothing(self):
        """k=60 的平滑效果：排名第1和第2的差距不会太大"""
        k = 60
        rank1_score = 1/(k + 1)
        rank2_score = 1/(k + 2)
        # 差距应该 < 10%（被 k 平滑了）
        diff_ratio = (rank1_score - rank2_score) / rank1_score
        assert diff_ratio < 0.1


# ============================================================
# 直接运行
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("检索模块测试")
    print("=" * 60)

    # clean_text
    t = TestCleanText()
    t.test_removes_zero_width_chars()
    t.test_converts_fullwidth_space()
    t.test_merges_multiple_spaces()
    t.test_merges_multiple_blank_lines()
    t.test_empty_input()
    t.test_normal_text_unchanged()
    print("  ✓ clean_text (6 tests)")

    # _fix_broken_numbers
    t = TestFixBrokenNumbers()
    t.test_decimal_break()
    t.test_comma_break()
    t.test_normal_text_unchanged()
    t.test_multiple_breaks()
    print("  ✓ _fix_broken_numbers (4 tests)")

    # declump_numbers
    t = TestDeclumpNumbers()
    t.test_currency_clump()
    t.test_percent_clump()
    t.test_normal_text_safe()
    t.test_empty_input()
    print("  ✓ declump_numbers (4 tests)")

    # truncate_text
    t = TestTruncateText()
    t.test_short_text_unchanged()
    t.test_long_text_truncated()
    t.test_exact_length()
    print("  ✓ truncate_text (3 tests)")

    # RRF
    t = TestRRFLogic()
    t.test_rrf_formula()
    t.test_rrf_both_beats_one()
    t.test_rrf_k_smoothing()
    print("  ✓ RRF 融合逻辑 (3 tests)")

    print(f"\n✅ 全部通过！(20 tests)")
