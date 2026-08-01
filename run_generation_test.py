"""
Phase 7 测试脚本：端到端问答（检索 + LLM 生成带引用的答案）
============================================================
完整测试 RAG 管道的最终形态：
  用户问题 → Query 改写 → 混合检索 → RRF 融合 → Small-to-Big → Rerank → LLM 生成答案

底层使用 src/pipeline/rag_pipeline.py 的 RAGPipeline.ask() 方法。

用法:
    # 单个问题（默认启用改写）
    python run_generation_test.py "德明利2024年营业收入是多少"

    # 跳过 Query 改写（更快，省一次 API 调用）
    python run_generation_test.py --no-rewrite "顺络电子的研发费用"

    # 不传问题 → 跑一组内置测试题，批量看效果
    python run_generation_test.py

    # 显示完整 Prompt 和 LLM 原始返回（调试用）
    python run_generation_test.py --verbose "华明装备的主营业务是什么"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.rag_pipeline import RAGPipeline
from src.generator.qa_generator import QAGenerator


# 一组覆盖不同问题类型的测试题（面试演示 / 自测用）
DEFAULT_QUESTIONS = [
    "德明利2024年营业收入是多少",        # 数值类
    "顺络电子2024年的研发投入是多少",      # 数值类
    "华明装备的主营业务是什么",            # 名称/描述类
    "狮头股份2024年是否盈利",              # 是否类
    "晶方科技2024年净利润同比是增长还是下降",  # 判断类
]


def run_one(pipeline: RAGPipeline, query: str, verbose: bool = False):
    """对单个问题执行端到端问答并打印结果。"""
    # ask() 内部会先检索再生成，返回带引用的答案
    result = pipeline.ask(query)

    print(f"\n{'='*70}")
    print(f"❓ 问题: {query}")
    print(f"{'='*70}")

    # 检索阶段概览
    sr = result["search_result"]
    print(f"🔎 检索: {len(sr['child_results'])} 子块 → "
          f"{len(result['parent_contexts'])} 父块 | "
          f"检索耗时 {sr['total_time']:.1f}s")

    # 答案
    print(f"\n✅ 答案: {result['answer']}")
    print(f"   纯答案: {result['value']}")
    print(f"   引用编号: {result['cited_indices']}")

    # 引用来源
    refs = result["references"]
    if refs:
        print(f"   📚 引用来源 ({len(refs)} 条):")
        for r in refs:
            print(f"      - {r['company']} | SHA1 {r['pdf_sha1'][:12]}... "
                  f"| 第 {r['page_index']} 页")
    else:
        print("   📚 引用来源: 无（答案可能为 N/A）")

    # 耗时与 token
    usage = result.get("usage", {})
    print(f"\n⏱  生成耗时 {result['gen_timing']:.1f}s | "
          f"端到端总耗时 {result['total_time']:.1f}s | "
          f"Token {usage.get('total_tokens', 0)}")

    # 调试模式：打印送入 LLM 的上下文和原始返回
    if verbose:
        print(f"\n{'-'*70}")
        print("🔧 [调试] 送入 LLM 的父块上下文:")
        for i, p in enumerate(result["parent_contexts"], 1):
            print(f"  [{i}] {p.get('company')} p{p.get('page_nums')} "
                  f"(rerank={p.get('rerank_score', 0):.3f}): "
                  f"{p.get('text', '')[:120]}...")

    return result


def main():
    args = sys.argv[1:]
    use_rewrite = True
    verbose = False
    query = None

    # 简易命令行参数解析
    i = 0
    while i < len(args):
        if args[i] == "--no-rewrite":
            use_rewrite = False
            i += 1
        elif args[i] == "--verbose":
            verbose = True
            i += 1
        elif not args[i].startswith("--"):
            query = args[i]
            i += 1
        else:
            i += 1

    # 创建一个复用的 Pipeline（组件延迟加载，跨问题复用，避免反复加载模型）
    pipeline = RAGPipeline(use_rewrite=use_rewrite)

    if query:
        # 单题模式
        run_one(pipeline, query, verbose=verbose)
    else:
        # 批量模式：跑内置测试题
        print(f"未指定问题，运行 {len(DEFAULT_QUESTIONS)} 个内置测试题...\n")
        for q in DEFAULT_QUESTIONS:
            try:
                run_one(pipeline, q, verbose=verbose)
            except Exception as e:
                print(f"\n❌ 问题 '{q}' 处理失败: {e}")


if __name__ == "__main__":
    main()
