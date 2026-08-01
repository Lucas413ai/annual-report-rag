"""
评测评分器（Scorer）—— Phase 9 核心
====================================
对齐 Enterprise RAG Challenge 的官方评分规则（rank.py），
并针对 LLM 输出的"脏答案"做容错清洗。

评分维度（与官方一致）：
1. 答案正确性（val_score）：
   - number : 相对误差 < 1% → 满分 1.0
   - boolean: 大小写不敏感匹配 → 1.0
   - name   : 去空格+小写后精确匹配 → 1.0
   - names  : Jaccard 相似度（交集/并集）
   - N/A    : 预测和标准答案都是 N/A → 1.0（防幻觉的关键）

2. 引用正确性（ref_score）：
   - 起始 1.0
   - 每条"错误引用"（不在标准引用池里）扣 0.1
   - 每个"缺失的必要引用池"（标准答案有多个可接受的引用组，
     每组至少要命中一个）扣 0.25
   - 最低 0.0

3. 综合分 = val_score + ref_score / 2（与官方 rank.py 第195行一致）

为什么需要答案解析（parse）？
比赛选手提交的是规整数据，而我们的 LLM 经常输出：
   "406,100,000 USD"、"约 15.6 亿元"、"Yes, it did"
直接字符串比对会全错。所以这里做了一层清洗：
   - number: 抽出第一个数字，去千分位/货币符号/中文单位
   - boolean: 识别 yes/no/true/false/是/否
   - name/names: 去标点、统一大小写
"""

import re
from dataclasses import dataclass, field


# ============================================================
# 答案解析（把 LLM 的脏输出清洗成可比较的标准形式）
# ============================================================

# 中文数字单位 → 倍数（处理 "15.6亿元" 这种）
_CN_UNIT_MULTIPLIER = {
    "亿": 1e8,
    "万": 1e4,
    "千": 1e3,
    "百万": 1e6,
}


def parse_number(raw) -> float | None:
    """
    从 LLM 输出中解析出一个浮点数。

    处理逻辑：
    1. 已经是数字类型 → 直接返回
    2. 去掉货币符号（$ € ¥ £）、千分位逗号、空格
    3. 识别中文单位（亿/万）并换算
    4. 用正则抽出第一个合法数字（含负数、小数、百分比）

    示例:
        "406,100,000 USD" → 406100000.0
        "约 15.6 亿元"     → 1560000000.0
        "$1,234.5"        → 1234.5
        "-12%"           → -12.0
        "N/A"            → None
    """
    # 已经是数字
    if isinstance(raw, (int, float)):
        return float(raw)
    if not isinstance(raw, str):
        return None

    text = raw.strip()
    if text.lower() in ("n/a", "na", ""):
        return None

    # 去掉常见的货币符号和空格
    text = re.sub(r"[$€¥£￥\s]", "", text)

    # 处理百分比（去掉 %，但保留数字本身）
    text = text.replace("%", "")

    # 处理中文单位（先检测，因为换算后要替换掉单位字符）
    multiplier = 1.0
    for unit, mult in _CN_UNIT_MULTIPLIER.items():
        if unit in text:
            multiplier = mult
            text = text.replace(unit, "")
            break  # 一次只处理一个单位

    # 去掉千分位逗号（注意：小数点保留）
    text = text.replace(",", "")

    # 抽出第一个合法数字（支持负号、小数点）
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None

    try:
        return float(match.group()) * multiplier
    except ValueError:
        return None


def parse_boolean(raw) -> str | None:
    """
    把 LLM 输出归一化成 "yes" / "no"。

    支持: yes/no, true/false, 是/否, y/n, 1/0
    返回 None 表示无法判断。
    """
    if isinstance(raw, bool):
        return "yes" if raw else "no"
    if not isinstance(raw, str):
        return None

    text = raw.strip().lower()
    if not text:
        return None

    # 取第一个词（处理 "Yes, it did" 这种）
    first = re.split(r"[\s,，。.!！?？;；:：]", text)[0]

    if first in ("yes", "true", "y", "1", "是", "对", "正确", "有"):
        return "yes"
    if first in ("no", "false", "n", "0", "否", "不对", "没有", "无"):
        return "no"
    return None


def parse_name(raw) -> str:
    """
    归一化单个名称：去首尾空格 + 去末尾标点 + 小写。

    评测时 name 类型用精确匹配（去空格+小写），所以这里只做最小清洗。
    """
    if not isinstance(raw, str):
        return str(raw).strip().lower() if raw is not None else ""
    # 去首尾空格，去末尾的句号/逗号
    text = raw.strip().rstrip(".,;，。；").strip()
    return text.lower()


def parse_names(raw) -> list[str]:
    """
    把 LLM 输出解析成名称列表（names 类型用）。

    支持的分隔符：逗号、顿号、分号、换行、and
    每个名称做 parse_name 归一化，去重。
    """
    if isinstance(raw, list):
        items = [str(x) for x in raw]
    elif isinstance(raw, str):
        # 先去掉引用标记 [1] [2]
        text = re.sub(r"\[\d+\]", "", raw)
        # 用多种分隔符切分（包括 " and "）
        text = re.sub(r"\s+and\s+", ",", text, flags=re.IGNORECASE)
        items = re.split(r"[,，、;；\n]", text)
    else:
        items = []

    names = []
    seen = set()
    for item in items:
        n = parse_name(item)
        if n and n not in seen:
            seen.add(n)
            names.append(n)
    return names


# ============================================================
# 单题评分：答案正确性
# ============================================================

def compare_value(kind: str, expected_list: list, predicted_raw) -> float:
    """
    计算单题的答案分数（0.0 ~ 1.0）。

    参数:
        kind: 题目类型 number/boolean/name/names
        expected_list: 标准答案列表（可能有多个可接受答案，取最高分）
        predicted_raw: LLM 的原始预测值

    返回:
        分数（0.0 ~ 1.0）

    逻辑对齐 rank.py 的 compare()，但增加了 LLM 输出清洗。
    """
    predicted_raw = predicted_raw if predicted_raw is not None else ""

    # ── N/A 处理（防幻觉核心）──
    pred_is_na = _is_na(predicted_raw)
    # 标准答案只要有一个是 N/A 就视为 N/A 题
    exp_has_na = any(_is_na(e) for e in expected_list)

    if pred_is_na and exp_has_na:
        return 1.0  # 正确识别为 N/A
    if pred_is_na or exp_has_na:
        # 一个是 N/A 一个不是 → 错误
        # 但要小心：如果标准答案有多个且含非NA选项，预测NA仍算错
        return 0.0

    # ── 分题型评分（标准答案可能有多个，取最高分）──
    best = 0.0
    for expected in expected_list:
        score = _compare_one(kind, expected, predicted_raw)
        if score > best:
            best = score
    return best


def _compare_one(kind: str, expected, predicted_raw) -> float:
    """单个标准答案 vs 预测值的比较。"""

    if kind == "number":
        exp_num = parse_number(expected)
        pred_num = parse_number(predicted_raw)
        if exp_num is None or pred_num is None:
            return 0.0
        # 相对误差 < 1% → 满分（对齐 rank.py）
        if exp_num == 0:
            return 1.0 if pred_num == 0 else 0.0
        if abs(pred_num - exp_num) < 0.01 * abs(exp_num):
            return 1.0
        return 0.0

    elif kind == "boolean":
        exp_b = parse_boolean(expected)
        pred_b = parse_boolean(predicted_raw)
        if exp_b is None or pred_b is None:
            return 0.0
        return 1.0 if exp_b == pred_b else 0.0

    elif kind == "name":
        exp_n = parse_name(expected)
        pred_n = parse_name(predicted_raw)
        return 1.0 if exp_n and exp_n == pred_n else 0.0

    elif kind == "names":
        exp_set = set(parse_names(expected))
        pred_set = set(parse_names(predicted_raw))
        if not exp_set:
            return 1.0 if not pred_set else 0.0
        # Jaccard 相似度（对齐 rank.py）
        intersection = len(exp_set & pred_set)
        union = len(exp_set | pred_set)
        return intersection / union if union > 0 else 0.0

    else:
        raise ValueError(f"未知的题目类型: {kind}")


def _is_na(value) -> bool:
    """判断一个值是否是 N/A。"""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ("n/a", "na", "")
    return False


# ============================================================
# 单题评分：引用正确性
# ============================================================

def score_references(
    predicted_refs: list[str],
    reference_pools: list[list[str]],
) -> float:
    """
    计算引用分数（对齐 rank.py 第162-185行）。

    参数:
        predicted_refs: 预测的引用列表，格式 ["sha1:page", ...]
        reference_pools: 标准引用池，格式 [["sha1:page", ...], ...]
                         每个内层列表是一个"可接受的引用组"，
                         每组至少要命中一个才算覆盖了该证据。

    返回:
        引用分数（0.0 ~ 1.0）

    扣分规则：
        - 起始 1.0
        - 每条错误引用（不在任何标准池里）扣 0.1
        - 每个未覆盖的必要引用组扣 0.25
        - 最低 0.0
    """
    # 标准答案本身就是 N/A（无引用池）且预测也没引用 → 满分
    if not reference_pools and not predicted_refs:
        return 1.0

    # 把所有引用池摊平成一个大集合（用于判断"错误引用"）
    all_expected = set()
    for pool in reference_pools:
        all_expected.update(pool)

    score = 1.0

    # 扣分1：每条错误引用扣 0.1
    for ref in predicted_refs:
        if ref not in all_expected:
            score -= 0.1

    # 扣分2：每个未覆盖的必要引用组扣 0.25
    predicted_set = set(predicted_refs)
    for pool in reference_pools:
        covered = len(predicted_set & set(pool)) > 0
        if not covered:
            score -= 0.25

    return max(0.0, score)


# ============================================================
# 单题综合评分结果
# ============================================================

@dataclass
class QuestionScore:
    """单题的完整评分结果（用于报告和调试）。"""
    question: str
    kind: str
    predicted: object                       # LLM 原始预测
    expected: list                          # 标准答案列表
    value_score: float                      # 答案分（0~1）
    ref_score: float                        # 引用分（0~1）
    predicted_refs: list[str] = field(default_factory=list)
    expected_pools: list[list[str]] = field(default_factory=list)
    debug: str = ""                         # 调试信息

    @property
    def total_score(self) -> float:
        """综合分 = 答案分 + 引用分/2（对齐官方）"""
        return self.value_score + self.ref_score / 2.0


def score_question(
    question: str,
    kind: str,
    predicted,
    expected_answers: list,
    predicted_refs: list[str] = None,
    reference_pools: list[list[str]] = None,
) -> QuestionScore:
    """
    对单题做完整评分（答案 + 引用）。

    参数:
        question: 题目文本
        kind: 题目类型
        predicted: LLM 预测值（原始）
        expected_answers: 标准答案列表
        predicted_refs: 预测引用 ["sha1:page", ...]
        reference_pools: 标准引用池 [[...], ...]

    返回:
        QuestionScore 对象
    """
    predicted_refs = predicted_refs or []
    reference_pools = reference_pools or []

    val = compare_value(kind, expected_answers, predicted)
    ref = score_references(predicted_refs, reference_pools)

    debug = f"val={val:.2f}, ref={ref:.2f}, pred={predicted!r}, exp={expected_answers}"

    return QuestionScore(
        question=question,
        kind=kind,
        predicted=predicted,
        expected=expected_answers,
        value_score=val,
        ref_score=ref,
        predicted_refs=predicted_refs,
        expected_pools=reference_pools,
        debug=debug,
    )


# ============================================================
# 自测（直接运行本文件时跑一遍，验证评分逻辑）
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Scorer 自测")
    print("=" * 60)

    # number 测试
    assert compare_value("number", ["406100000.0"], "406,100,000 USD") == 1.0
    assert compare_value("number", ["406100000.0"], "406000000") == 1.0  # 误差<1%
    assert compare_value("number", ["406100000.0"], "500000000") == 0.0
    assert compare_value("number", ["1560000000.0"], "约15.6亿元") == 1.0
    print("  ✓ number 评分")

    # boolean 测试
    assert compare_value("boolean", ["True"], "yes") == 1.0
    assert compare_value("boolean", ["True"], "Yes, it did") == 1.0
    assert compare_value("boolean", ["False"], "no") == 1.0
    assert compare_value("boolean", ["True"], "no") == 0.0
    print("  ✓ boolean 评分")

    # name 测试
    assert compare_value("name", ["John Smith"], "john smith") == 1.0
    assert compare_value("name", ["John Smith"], "John Smith.") == 1.0
    assert compare_value("name", ["John Smith"], "Jane Doe") == 0.0
    print("  ✓ name 评分")

    # names 测试（Jaccard）
    j = compare_value("names", ["CEO, CFO"], "CEO, CFO, CTO")
    assert abs(j - 2/3) < 0.01, j
    print(f"  ✓ names 评分 (Jaccard={j:.3f})")

    # N/A 测试（防幻觉）
    assert compare_value("number", ["N/A"], "N/A") == 1.0
    assert compare_value("number", ["N/A"], "12345") == 0.0
    assert compare_value("number", ["12345"], "N/A") == 0.0
    print("  ✓ N/A 评分（防幻觉）")

    # 引用评分测试
    pools = [["abc:5", "abc:6"], ["def:10"]]
    # 命中两个池各一个 → 满分
    assert score_references(["abc:5", "def:10"], pools) == 1.0
    # 缺第二个池 → 扣 0.25
    assert abs(score_references(["abc:5"], pools) - 0.75) < 0.01
    # 有个错误引用 → 扣 0.1
    assert abs(score_references(["abc:5", "def:10", "xyz:99"], pools) - 0.9) < 0.01
    print("  ✓ 引用评分")

    print("\n✅ 所有评分测试通过！")
