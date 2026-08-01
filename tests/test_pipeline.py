"""
评测评分器 + 管道逻辑测试
==========================
测试 scorer.py 的评分函数（纯逻辑，不需要 GPU / API / 索引）。
这是项目中最适合单元测试的模块——所有评分规则都可以脱离模型独立验证。

运行方式：
    python -m pytest tests/test_pipeline.py -v
    或
    python tests/test_pipeline.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from enterprise_rag_eval.scorer import (
    parse_number,
    parse_boolean,
    parse_name,
    parse_names,
    compare_value,
    score_references,
    score_question,
)


# ============================================================
# parse_number 测试（数字解析）
# ============================================================

class TestParseNumber:
    """LLM 输出的脏数字 → 标准浮点数"""

    def test_plain_number(self):
        assert parse_number("12345") == 12345.0

    def test_float(self):
        assert parse_number(3.14) == 3.14

    def test_int(self):
        assert parse_number(42) == 42.0

    def test_comma_separated(self):
        """千分位逗号"""
        assert parse_number("406,100,000") == 406100000.0

    def test_currency_symbol(self):
        """货币符号"""
        assert parse_number("$1,234.5") == 1234.5
        assert parse_number("¥99.9") == 99.9
        assert parse_number("€500") == 500.0

    def test_chinese_unit_yi(self):
        """中文单位：亿"""
        assert parse_number("15.6亿元") == 1560000000.0

    def test_chinese_unit_wan(self):
        """中文单位：万"""
        assert parse_number("5230万") == 52300000.0

    def test_percentage(self):
        """百分比（去掉%，保留数字）"""
        assert parse_number("96.72%") == 96.72

    def test_negative(self):
        """负数"""
        assert parse_number("-12.5%") == -12.5

    def test_with_unit_suffix(self):
        """带单位后缀"""
        assert parse_number("406,100,000 USD") == 406100000.0

    def test_na_returns_none(self):
        """N/A → None"""
        assert parse_number("N/A") is None
        assert parse_number("na") is None
        assert parse_number("") is None

    def test_none_input(self):
        assert parse_number(None) is None

    def test_no_number_in_text(self):
        """文本中没有数字"""
        assert parse_number("没有数据") is None


# ============================================================
# parse_boolean 测试（布尔解析）
# ============================================================

class TestParseBoolean:

    def test_yes_variants(self):
        assert parse_boolean("yes") == "yes"
        assert parse_boolean("Yes") == "yes"
        assert parse_boolean("true") == "yes"
        assert parse_boolean("是") == "yes"
        assert parse_boolean("对") == "yes"

    def test_no_variants(self):
        assert parse_boolean("no") == "no"
        assert parse_boolean("No") == "no"
        assert parse_boolean("false") == "no"
        assert parse_boolean("否") == "no"

    def test_sentence_with_yes(self):
        """'Yes, it did' → yes（取第一个词）"""
        assert parse_boolean("Yes, it did") == "yes"

    def test_bool_type(self):
        assert parse_boolean(True) == "yes"
        assert parse_boolean(False) == "no"

    def test_ambiguous_returns_none(self):
        assert parse_boolean("maybe") is None
        assert parse_boolean("") is None
        assert parse_boolean(None) is None


# ============================================================
# parse_name / parse_names 测试
# ============================================================

class TestParseName:

    def test_basic(self):
        assert parse_name("John Smith") == "john smith"

    def test_trailing_punctuation(self):
        assert parse_name("John Smith.") == "john smith"
        assert parse_name("张三，") == "张三"

    def test_already_lowercase(self):
        assert parse_name("alice") == "alice"


class TestParseNames:

    def test_comma_separated(self):
        result = parse_names("Alice, Bob, Charlie")
        assert result == ["alice", "bob", "charlie"]

    def test_chinese_comma(self):
        result = parse_names("李虎，杜铁军")
        assert result == ["李虎", "杜铁军"]

    def test_deduplication(self):
        result = parse_names("Alice, alice, ALICE")
        assert result == ["alice"]

    def test_with_reference_marks(self):
        """去掉 [1] [2] 引用标记"""
        result = parse_names("Alice[1], Bob[2]")
        assert result == ["alice", "bob"]

    def test_and_separator(self):
        result = parse_names("Alice and Bob")
        assert result == ["alice", "bob"]

    def test_list_input(self):
        result = parse_names(["Alice", "Bob"])
        assert result == ["alice", "bob"]


# ============================================================
# compare_value 测试（答案评分）
# ============================================================

class TestCompareValue:

    # ── number ──
    def test_number_exact(self):
        assert compare_value("number", ["406100000.0"], "406,100,000 USD") == 1.0

    def test_number_within_1_percent(self):
        """相对误差 < 1% → 满分"""
        assert compare_value("number", ["406100000.0"], "406000000") == 1.0

    def test_number_beyond_1_percent(self):
        """相对误差 > 1% → 零分"""
        assert compare_value("number", ["406100000.0"], "500000000") == 0.0

    def test_number_chinese_unit(self):
        """中文单位换算"""
        assert compare_value("number", ["1560000000.0"], "约15.6亿元") == 1.0

    def test_number_zero(self):
        assert compare_value("number", ["0"], "0") == 1.0
        assert compare_value("number", ["0"], "100") == 0.0

    # ── boolean ──
    def test_boolean_match(self):
        assert compare_value("boolean", ["True"], "yes") == 1.0
        assert compare_value("boolean", ["False"], "no") == 1.0

    def test_boolean_mismatch(self):
        assert compare_value("boolean", ["True"], "no") == 0.0

    def test_boolean_sentence(self):
        assert compare_value("boolean", ["True"], "Yes, it did") == 1.0

    # ── name ──
    def test_name_case_insensitive(self):
        assert compare_value("name", ["John Smith"], "john smith") == 1.0

    def test_name_trailing_dot(self):
        assert compare_value("name", ["John Smith"], "John Smith.") == 1.0

    def test_name_wrong(self):
        assert compare_value("name", ["John Smith"], "Jane Doe") == 0.0

    # ── names (Jaccard) ──
    def test_names_perfect_match(self):
        score = compare_value("names", ["Alice, Bob"], "Alice, Bob")
        assert score == 1.0

    def test_names_partial_overlap(self):
        """2/3 Jaccard"""
        score = compare_value("names", ["CEO, CFO"], "CEO, CFO, CTO")
        assert abs(score - 2/3) < 0.01

    def test_names_no_overlap(self):
        score = compare_value("names", ["Alice"], "Bob")
        assert score == 0.0

    # ── N/A 防幻觉 ──
    def test_na_correct(self):
        """预测 N/A + 标准 N/A → 满分"""
        assert compare_value("number", ["N/A"], "N/A") == 1.0

    def test_na_wrong_pred(self):
        """标准 N/A 但预测给了数字 → 零分"""
        assert compare_value("number", ["N/A"], "12345") == 0.0

    def test_na_wrong_expected(self):
        """标准有答案但预测 N/A → 零分"""
        assert compare_value("number", ["12345"], "N/A") == 0.0

    # ── 多个标准答案取最高 ──
    def test_multiple_expected_takes_best(self):
        """标准答案有多个，取最高分"""
        score = compare_value("number", ["100", "200"], "200")
        assert score == 1.0


# ============================================================
# score_references 测试（引用评分）
# ============================================================

class TestScoreReferences:

    def test_perfect_references(self):
        """完全正确引用 → 1.0"""
        pools = [["abc:5", "abc:6"], ["def:10"]]
        assert score_references(["abc:5", "def:10"], pools) == 1.0

    def test_missing_pool_penalty(self):
        """缺少一个引用池 → 扣 0.25"""
        pools = [["abc:5", "abc:6"], ["def:10"]]
        score = score_references(["abc:5"], pools)
        assert abs(score - 0.75) < 0.01

    def test_wrong_reference_penalty(self):
        """错误引用 → 扣 0.1"""
        pools = [["abc:5"]]
        score = score_references(["abc:5", "xyz:99"], pools)
        assert abs(score - 0.9) < 0.01

    def test_empty_both(self):
        """无引用池 + 无预测引用 → 满分"""
        assert score_references([], []) == 1.0

    def test_floor_at_zero(self):
        """最低 0 分"""
        pools = [["a:1"], ["b:2"], ["c:3"], ["d:4"], ["e:5"]]
        score = score_references(["x:99", "y:99"], pools)
        assert score == 0.0


# ============================================================
# score_question 测试（综合评分）
# ============================================================

class TestScoreQuestion:

    def test_perfect_score(self):
        """满分场景"""
        result = score_question(
            question="营收？",
            kind="number",
            predicted="406,100,000",
            expected_answers=["406100000.0"],
            predicted_refs=["abc:5"],
            reference_pools=[["abc:5"]],
        )
        assert result.value_score == 1.0
        assert result.ref_score == 1.0
        assert result.total_score == 1.5  # 1.0 + 1.0/2

    def test_wrong_answer_correct_ref(self):
        """答案错 + 引用对"""
        result = score_question(
            question="营收？",
            kind="number",
            predicted="999",
            expected_answers=["406100000.0"],
            predicted_refs=["abc:5"],
            reference_pools=[["abc:5"]],
        )
        assert result.value_score == 0.0
        assert result.ref_score == 1.0

    def test_correct_answer_wrong_ref(self):
        """答案对 + 引用错"""
        result = score_question(
            question="营收？",
            kind="number",
            predicted="406100000",
            expected_answers=["406100000.0"],
            predicted_refs=["xyz:99"],
            reference_pools=[["abc:5"]],
        )
        assert result.value_score == 1.0
        assert result.ref_score < 1.0  # 错误引用+缺失池 → 扣分


# ============================================================
# 直接运行
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("评测评分器测试")
    print("=" * 60)

    # parse_number
    t = TestParseNumber()
    for method in [m for m in dir(t) if m.startswith("test_")]:
        getattr(t, method)()
    print(f"  ✓ parse_number ({len([m for m in dir(t) if m.startswith('test_')])} tests)")

    # parse_boolean
    t = TestParseBoolean()
    for method in [m for m in dir(t) if m.startswith("test_")]:
        getattr(t, method)()
    print(f"  ✓ parse_boolean ({len([m for m in dir(t) if m.startswith('test_')])} tests)")

    # parse_name / parse_names
    t = TestParseName()
    for method in [m for m in dir(t) if m.startswith("test_")]:
        getattr(t, method)()
    print(f"  ✓ parse_name ({len([m for m in dir(t) if m.startswith('test_')])} tests)")

    t = TestParseNames()
    for method in [m for m in dir(t) if m.startswith("test_")]:
        getattr(t, method)()
    print(f"  ✓ parse_names ({len([m for m in dir(t) if m.startswith('test_')])} tests)")

    # compare_value
    t = TestCompareValue()
    for method in [m for m in dir(t) if m.startswith("test_")]:
        getattr(t, method)()
    print(f"  ✓ compare_value ({len([m for m in dir(t) if m.startswith('test_')])} tests)")

    # score_references
    t = TestScoreReferences()
    for method in [m for m in dir(t) if m.startswith("test_")]:
        getattr(t, method)()
    print(f"  ✓ score_references ({len([m for m in dir(t) if m.startswith('test_')])} tests)")

    # score_question
    t = TestScoreQuestion()
    for method in [m for m in dir(t) if m.startswith("test_")]:
        getattr(t, method)()
    print(f"  ✓ score_question ({len([m for m in dir(t) if m.startswith('test_')])} tests)")

    print(f"\n✅ 全部通过！")
