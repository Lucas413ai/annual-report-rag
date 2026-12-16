"""Text-only demo. Default mode runs against local PDFs without keys or network."""
from argparse import ArgumentParser

from src.agent.assistant import AnnualReportAssistant
from src.config import DATA_DIR
from src.finance.store import FinanceStore


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="单次提问，省略时进入连续对话")
    parser.add_argument("--react", action="store_true", help="启用原文检索和外部模型，需索引及密钥")
    args = parser.parse_args()
    store = FinanceStore()
    if not store.companies():
        parser.error("请先运行 python run_finance.py")
    agent = None
    if args.react:
        from src.agent import ReActAgent
        from src.pipeline.rag_pipeline import RAGPipeline
        agent = ReActAgent(RAGPipeline(use_rewrite=False), pdf_dir=DATA_DIR, use_rewrite=False)
    service = AnnualReportAssistant(agent, store=store)
    history = []
    if not args.question:
        print(("已启用 ReAct。" if agent else "本地财务表模式。") +
              "输入 /reset 清空记录，输入 /quit 退出。")
    while True:
        try:
            question = args.question or input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if question == "/quit":
            return
        if question == "/reset":
            history.clear()
        elif question:
            result = service.ask(question, history)
            print(result["answer"] if result["answer"] != "N/A" else "证据不足或服务不可用。")
            for ref in result["references"]:
                name = ref.get("file_name") or ref["company"]
                page = ref["page_index"]
                print(f"[{ref['cited_index']}] {name}", f"PDF 第 {page + 1} 页" if page is not None else "报告目录")
            if result["status"] != "error" and not result.get("preserve_context"):
                history = (history + [{"role": "user", "content": result.get("history_question", question)},
                                      {"role": "assistant", "content": result["answer"]}])[-8:]
        if args.question:
            return


if __name__ == "__main__":
    main()
