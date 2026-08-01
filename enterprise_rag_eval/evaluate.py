"""
评测运行器（Evaluator）—— Phase 9 核心
========================================
把一批题目喂给 RAG 管线，收集答案，用 scorer 评分，生成报告。

设计要点：
1. 支持两套评测（ERC 英文 / 中文），通过 index_dir + lang 切换
2. 答案格式归一化：把 pipeline 返回的 value 清洗成标准形式
   （boolean → yes/no，number → 纯数字，names → 列表）
3. 断点续跑：每答完一题就把原始结果写到 predictions.json，
   中途失败可以从断点继续（40 题 + API 调用，挂了重来很亏）
4. 详细日志：每题记录检索到的 chunks、rerank 结果、生成日志，
   便于调试和面试讲解（SKILL.md 9.4 要求）

评测数据格式：
    questions.json（ERC 原版）:
        [{"question": "...", "schema": "number", "answer": null}, ...]
    answers.json（标准答案，人工标注后）:
        {"<question_text>": {"kind": "number",
                             "answers": ["406100000.0"],
                             "reference_pools": [["sha1:page", ...]]}, ...}
"""

import sys
import json
import time
import re
from pathlib import Path
from datetime import datetime

# 把项目根目录加入 sys.path（为了能 import src 和 scorer）
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.rag_pipeline import RAGPipeline
from src.utils.helpers import get_logger

from enterprise_rag_eval.scorer import (
    score_question,
    parse_boolean,
    parse_number,
    parse_names,
    QuestionScore,
)

logger = get_logger("evaluate")


# ============================================================
# 答案归一化：把 pipeline 的 value 转成评分器能用的标准形式
# ============================================================

def normalize_prediction(kind: str, raw_value) -> object:
    """
    把 RAG 管线返回的原始 value 归一化成标准答案可比较的形式。

    为什么需要这一步？
    pipeline 返回的 value 是字符串（如 "Yes[1]"、"406,100,000[2]"），
    而 scorer 需要的是干净的形式（yes、406100000.0）。

    参数:
        kind: 题目类型
        raw_value: pipeline 返回的原始字符串

    返回:
        归一化后的值（float / str / list[str]）
    """
    # 第一步：统一剥掉答案里的引用标记 [1][2]...
    # LLM 输出如 "Yes[1]"、"406,100,000[2]"，标记会干扰后续解析
    # （尤其 boolean 会把 "yes[1]" 当成整体导致识别失败）。
    if isinstance(raw_value, str):
        raw_value = re.sub(r"\[\d+\]", "", raw_value).strip()

    # N/A 优先判断（任何题型都可能答 N/A）
    if isinstance(raw_value, str) and raw_value.strip().lower() in ("n/a", "na"):
        return "N/A"

    if kind == "number":
        num = parse_number(raw_value)
        return num if num is not None else raw_value

    elif kind == "boolean":
        b = parse_boolean(raw_value)
        return b if b is not None else raw_value

    elif kind == "name":
        # name 保留原始字符串（scorer 内部做小写匹配）
        return str(raw_value).strip() if raw_value else ""

    elif kind == "names":
        return parse_names(raw_value)

    return raw_value


# ============================================================
# 引用格式转换：pipeline 的 references → "sha1:page" 列表
# ============================================================

def extract_ref_strings(references: list[dict]) -> list[str]:
    """
    把 pipeline 返回的引用字典列表转成 "sha1:page" 字符串列表。

    pipeline 的引用格式:
        [{"pdf_sha1": "abc...", "page_index": 5, "company": "..."}, ...]

    scorer 需要的格式（对齐 ERC rank.py）:
        ["abc...:5", ...]

    去重（同一 sha1:page 只记一次）。
    """
    refs = []
    seen = set()
    for r in references or []:
        sha1 = r.get("pdf_sha1", "")
        page = r.get("page_index", 0)
        key = f"{sha1}:{page}"
        if key not in seen:
            seen.add(key)
            refs.append(key)
    return refs


# ============================================================
# 主评测器
# ============================================================

class Evaluator:
    """
    RAG 系统评测器。

    用法:
        evaluator = Evaluator(
            index_dir=ERC_INDEX_DIR,   # 用哪套索引
            lang="en",                 # 分词和 Prompt 语言
            use_rewrite=True,          # 是否启用 Query 改写
        )
        results = evaluator.run(
            questions=[...],           # 题目列表
            answers={...},             # 标准答案（可为空，则只产候选答案）
            output_dir=Path("..."),    # 结果输出目录
        )
    """

    def __init__(
        self,
        index_dir=None,
        lang: str = "zh",
        use_rewrite: bool = True,
        top_k: int = None,
    ):
        """
        参数:
            index_dir: 索引目录（None=中文默认，ERC_INDEX_DIR=英文）
            lang: 语言（影响 BM25 分词 + LLM Prompt）
            use_rewrite: 是否启用 Query 改写（HyDE + Multi-Query）
            top_k: 最终上下文数量
        """
        self.index_dir = index_dir
        self.lang = lang
        self.use_rewrite = use_rewrite
        self.top_k = top_k
        self._pipeline = None  # 延迟加载（模型加载较慢）

    def _get_pipeline(self) -> RAGPipeline:
        """延迟加载 RAG 管线（第一次调用时才初始化，加载所有模型）。"""
        if self._pipeline is None:
            logger.info("初始化 RAG 管线（加载 Embedding/Reranker 模型）...")
            self._pipeline = RAGPipeline(
                use_rewrite=self.use_rewrite,
                top_k=self.top_k,
                index_dir=self.index_dir,
                lang=self.lang,
            )
        return self._pipeline

    # ----------------------------------------------------------
    # 单题作答
    # ----------------------------------------------------------

    def answer_one(self, question: str) -> dict:
        """
        对单题执行完整 RAG 问答。

        返回:
            {
                "value": <归一化前的原始字符串>,
                "references": [{pdf_sha1, page_index, company}, ...],
                "num_contexts": int,
                "timing": float,
                "parent_contexts": [...],   # 检索到的上下文（调试用）
                "raw_answer": str,          # LLM 原始输出
            }
        """
        pipeline = self._get_pipeline()
        start = time.time()

        result = pipeline.ask(question)

        return {
            "value": result.get("value", ""),
            "raw_answer": result.get("answer", ""),
            "references": result.get("references", []),
            "num_contexts": len(result.get("parent_contexts", [])),
            "timing": time.time() - start,
            "parent_contexts": result.get("parent_contexts", []),
        }

    # ----------------------------------------------------------
    # 批量评测
    # ----------------------------------------------------------

    def run(
        self,
        questions: list[dict],
        answers: dict = None,
        output_dir: Path = None,
        limit: int = None,
    ) -> dict:
        """
        批量评测。

        参数:
            questions: 题目列表 [{"question": ..., "schema": ...}, ...]
            answers: 标准答案字典（可选；为空则只产候选答案不评分）
            output_dir: 结果输出目录（保存 predictions.json + report）
            limit: 只跑前 N 题（调试用）

        返回:
            汇总报告 dict
        """
        answers = answers or {}
        if limit:
            questions = questions[:limit]

        logger.info("=" * 60)
        logger.info(f"开始评测：{len(questions)} 题, lang={self.lang}, "
                    f"rewrite={self.use_rewrite}, 标准答案={len(answers)} 题")
        logger.info("=" * 60)

        # 断点续跑：加载已有预测
        predictions_path = output_dir / "predictions.json" if output_dir else None
        done = {}
        if predictions_path and predictions_path.exists():
            with open(predictions_path, "r", encoding="utf-8") as f:
                done = {item["question"]: item for item in json.load(f)}
            logger.info(f"发现已有预测 {len(done)} 题，将跳过这些题（断点续跑）")

        predictions = list(done.values())
        total_start = time.time()

        for i, q in enumerate(questions, 1):
            q_text = q.get("question") or q.get("text")
            kind = q.get("schema") or q.get("kind")

            # 跳过已答过的
            if q_text in done:
                logger.info(f"[{i}/{len(questions)}] 跳过（已答）: {q_text[:50]}...")
                continue

            logger.info(f"[{i}/{len(questions)}] ({kind}) {q_text[:70]}...")

            try:
                result = self.answer_one(q_text)
                normalized = normalize_prediction(kind, result["value"])
                pred_refs = extract_ref_strings(result["references"])

                # 如果有标准答案，立即评分（实时反馈）
                score_info = None
                gt = answers.get(q_text)
                if gt:
                    qs = score_question(
                        question=q_text,
                        kind=gt.get("kind", kind),
                        predicted=normalized,
                        expected_answers=gt.get("answers", []),
                        predicted_refs=pred_refs,
                        reference_pools=gt.get("reference_pools", []),
                    )
                    score_info = {
                        "value_score": qs.value_score,
                        "ref_score": qs.ref_score,
                        "total_score": qs.total_score,
                    }
                    logger.info(
                        f"    → 预测={normalized!r} | 标准={gt.get('answers')} | "
                        f"val={qs.value_score:.2f} ref={qs.ref_score:.2f}"
                    )
                else:
                    logger.info(f"    → 预测={normalized!r}（无标准答案，仅产候选）")

                item = {
                    "question": q_text,
                    "kind": kind,
                    "raw_value": result["value"],
                    "normalized_value": normalized,
                    "predicted_refs": pred_refs,
                    "num_contexts": result["num_contexts"],
                    "timing": round(result["timing"], 2),
                    "score": score_info,
                    # 调试信息：检索到的上下文摘要
                    "top_contexts": [
                        {
                            "company": p.get("company", ""),
                            "pages": p.get("page_nums", []),
                            "rerank_score": round(p.get("rerank_score", 0), 4),
                            "text_preview": p.get("text", "")[:150],
                        }
                        for p in result["parent_contexts"][:5]
                    ],
                }
                predictions.append(item)

                # 每题落盘（断点续跑 + 防丢失）
                if predictions_path:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    with open(predictions_path, "w", encoding="utf-8") as f:
                        json.dump(predictions, f, ensure_ascii=False, indent=2)

            except Exception as e:
                logger.error(f"    ✗ 出错: {e}")
                predictions.append({
                    "question": q_text,
                    "kind": kind,
                    "error": str(e),
                })

        total_time = time.time() - total_start

        # ── 汇总评分（如果有标准答案）──
        report = self._summarize(predictions, answers, total_time)

        # 保存报告
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            report_path = output_dir / "report.json"
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            logger.info(f"报告已保存: {report_path}")

        return report

    # ----------------------------------------------------------
    # 汇总统计
    # ----------------------------------------------------------

    def _summarize(self, predictions: list[dict], answers: dict, total_time: float) -> dict:
        """
        汇总评分，生成报告。

        统计维度（SKILL.md 9.3 要求）：
        - 总体准确率（value_score 平均）
        - 各类问题准确率（number/boolean/name/names 分别）
        - N/A 正确率（防幻觉能力）
        - 引用准确率（ref_score 平均）
        """
        scored = [p for p in predictions if p.get("score")]
        n_total = len(scored)

        if n_total == 0:
            logger.warning("没有可评分的题目（缺少标准答案）")
            return {
                "total_questions": len(predictions),
                "scored_questions": 0,
                "note": "无标准答案，仅产出候选答案，请人工标注后重新评分",
                "total_time": round(total_time, 1),
            }

        # 总体
        avg_val = sum(p["score"]["value_score"] for p in scored) / n_total
        avg_ref = sum(p["score"]["ref_score"] for p in scored) / n_total
        avg_total = sum(p["score"]["total_score"] for p in scored) / n_total

        # 分题型
        by_kind = {}
        for p in scored:
            k = p["kind"]
            by_kind.setdefault(k, []).append(p["score"]["value_score"])
        kind_accuracy = {
            k: {
                "count": len(v),
                "accuracy": round(sum(v) / len(v), 4),
            }
            for k, v in by_kind.items()
        }

        # N/A 防幻觉统计
        na_stats = self._na_stats(predictions, answers)

        report = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "lang": self.lang,
            "use_rewrite": self.use_rewrite,
            "total_questions": len(predictions),
            "scored_questions": n_total,
            "overall": {
                "value_accuracy": round(avg_val, 4),
                "ref_accuracy": round(avg_ref, 4),
                "total_score": round(avg_total, 4),
            },
            "by_kind": kind_accuracy,
            "na_detection": na_stats,
            "total_time_seconds": round(total_time, 1),
            "avg_time_per_question": round(total_time / max(len(predictions), 1), 2),
        }

        # 打印报告
        self._print_report(report)
        return report

    def _na_stats(self, predictions: list[dict], answers: dict) -> dict:
        """
        统计 N/A 防幻觉能力。

        关键指标：
        - 标准答案是 N/A 的题里，模型正确答 N/A 的比例（防幻觉）
        - 标准答案非 N/A 的题里，模型错误答 N/A 的比例（漏答）
        """
        na_total = 0      # 标准答案是 N/A 的题数
        na_correct = 0    # 其中模型也答 N/A 的题数
        over_na = 0       # 标准答案非 N/A 但模型答了 N/A（漏答）
        non_na_total = 0

        for p in predictions:
            gt = answers.get(p["question"])
            if not gt:
                continue
            exp_answers = gt.get("answers", [])
            exp_is_na = any(
                isinstance(a, str) and a.strip().lower() in ("n/a", "na")
                for a in exp_answers
            )
            pred = p.get("normalized_value")
            pred_is_na = (
                (isinstance(pred, str) and pred.strip().lower() in ("n/a", "na"))
            )

            if exp_is_na:
                na_total += 1
                if pred_is_na:
                    na_correct += 1
            else:
                non_na_total += 1
                if pred_is_na:
                    over_na += 1

        return {
            "na_questions": na_total,
            "na_correctly_detected": na_correct,
            "na_precision": round(na_correct / na_total, 4) if na_total else None,
            "non_na_questions": non_na_total,
            "false_na": over_na,  # 把能答的题答成 N/A 了
            "false_na_rate": round(over_na / non_na_total, 4) if non_na_total else None,
        }

    def _print_report(self, report: dict):
        """漂亮地打印评测报告。"""
        logger.info("\n" + "=" * 60)
        logger.info("📊 评测报告")
        logger.info("=" * 60)
        logger.info(f"题目总数: {report['total_questions']}, 已评分: {report['scored_questions']}")

        if "overall" in report:
            o = report["overall"]
            logger.info(f"\n【总体】")
            logger.info(f"  答案准确率:   {o['value_accuracy']*100:.1f}%")
            logger.info(f"  引用准确率:   {o['ref_accuracy']*100:.1f}%")
            logger.info(f"  综合分:       {o['total_score']*100:.1f}")

            logger.info(f"\n【分题型准确率】")
            for k, v in report["by_kind"].items():
                logger.info(f"  {k:8s}: {v['accuracy']*100:5.1f}%  ({v['count']} 题)")

            na = report.get("na_detection", {})
            if na.get("na_questions"):
                logger.info(f"\n【N/A 防幻觉】")
                prec = na.get("na_precision")
                logger.info(f"  标准N/A题: {na['na_questions']}, 正确识别: {na['na_correctly_detected']}, "
                            f"识别率: {prec*100:.1f}%" if prec is not None else "  标准N/A题: 0")
            if na.get("non_na_questions"):
                fr = na.get("false_na_rate")
                logger.info(f"  漏答(误判N/A): {na['false_na']}/{na['non_na_questions']}, "
                            f"漏答率: {fr*100:.1f}%" if fr is not None else "")

        logger.info(f"\n总耗时: {report['total_time_seconds']}s, "
                    f"平均每题: {report['avg_time_per_question']}s")
        logger.info("=" * 60)


# ============================================================
# 便捷函数：加载题目和标准答案
# ============================================================

def load_questions(path: Path) -> list[dict]:
    """加载题目 JSON。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_answers(path: Path) -> dict:
    """加载标准答案 JSON（不存在则返回空字典）。"""
    if not path or not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
