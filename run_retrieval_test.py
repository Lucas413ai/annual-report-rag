"""
Phase 5 测试脚本：混合检索 + Query 改写 + Small-to-Big
========================================================
端到端测试检索管道：
  用户问题 → Query 改写 → 混合检索 → RRF 融合 → Small-to-Big 扩展 → 输出

底层使用 src/pipeline/rag_pipeline.py 中的 RAGPipeline 类。

用法:
    python run_retrieval_test.py "德明利2024年营业收入是多少"
    python run_retrieval_test.py --no-rewrite "顺络电子的研发费用"
    python run_retrieval_test.py --top-k 10 "华明装备的主营业务"
    python run_retrieval_test.py --simple "德明利的营收"     # 简化检索
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.rag_pipeline import RAGPipeline


def run_retrieval(query: str, use_rewrite: bool = True, top_k: int = None):
    """
    执行完整的检索管道。

    使用 RAGPipeline 类封装检索流程。

    参数:
        query: 用户问题
        use_rewrite: 是否启用 Query 改写
        top_k: 最终返回多少条父块上下文
    """
    total_start = time.time()

    # ── 创建 Pipeline 并执行检索 ──
    pipeline = RAGPipeline(use_rewrite=use_rewrite, top_k=top_k)
    result = pipeline.search(query)

    # ── 打印结果 ──
    print(f"\n{'='*70}")
    print(f"🔍 检索查询: {query}")
    print(f"{'='*70}")

    # Step 1: Query 改写
    if use_rewrite:
        print(f"\n📝 Step 1: Query 改写")
        print(f"  生成 {len(result['queries_used'])} 条查询:")
        for i, q in enumerate(result['queries_used']):
            label = {0: "原始", 1: "改写1", 2: "改写2", 3: "改写3",
                     4: "HyDE", 5: "扩展"}.get(i, f"查询{i}")
            print(f"    [{label}] {q[:80]}...")
        print(f"  改写耗时: {result['timing']['rewrite']:.1f}s")
    else:
        print(f"\n📝 Step 1: 跳过 Query 改写（--no-rewrite）")

    # Step 2: 混合检索
    print(f"\n🔎 Step 2: 混合检索（Dense + Sparse + RRF）")
    print(f"  检索到 {len(result['child_results'])} 条子块（{result['timing']['retrieval']:.1f}s）")

    print(f"\n  Top-5 子块:")
    for i, r in enumerate(result['child_results'][:5]):
        both = "D+S" if (r.get("dense_rank") and r.get("sparse_rank")) else \
               "D" if r.get("dense_rank") else "S"
        print(f"    #{i+1} [{r['rrf_score']:.4f}] ({both}) {r['company']} "
              f"p{r['page_nums']} | {r['text'][:60]}...")

    # Step 3: Small-to-Big
    parent_contexts = result['parent_contexts']
    print(f"\n📐 Step 3: Small-to-Big 上下文扩展")
    print(f"  {len(result['child_results'])} 子块 → {len(parent_contexts)} 父块（去重后）")
    print(f"  Top-{len(parent_contexts)} 父块作为 LLM 上下文:")
    for i, p in enumerate(parent_contexts):
        print(f"    #{i+1} [{p['best_rrf_score']:.4f}] {p['company']} "
              f"p{p['page_nums']} | {len(p['text'])}字 | "
              f"命中{p['num_hits']}子块 | {p['text'][:50]}...")

    # ── 汇总 ──
    print(f"\n{'='*70}")
    print(f"✅ 检索完成！")
    print(f"  总耗时: {result['total_time']:.1f}s")
    print(f"  最终上下文: {len(parent_contexts)} 个父块")
    print(f"{'='*70}")

    return result


def main():
    # 解析命令行参数
    args = sys.argv[1:]
    use_rewrite = True
    top_k = None
    query = None

    i = 0
    while i < len(args):
        if args[i] == "--no-rewrite":
            use_rewrite = False
            i += 1
        elif args[i] == "--top-k" and i + 1 < len(args):
            top_k = int(args[i + 1])
            i += 2
        elif not args[i].startswith("--"):
            query = args[i]
            i += 1
        else:
            i += 1

    if not query:
        # 默认测试问题
        query = "德明利2024年营业收入是多少"
        print(f"未指定查询，使用默认: '{query}'")

    run_retrieval(query, use_rewrite=use_rewrite, top_k=top_k)


if __name__ == "__main__":
    main()
