"""Incrementally sync the financial database from a directory of Chinese annual reports."""

import argparse
import json
from pathlib import Path

from src.config import DATA_DIR
from src.finance.store import FinanceStore


def main():
    parser = argparse.ArgumentParser(description="按内容摘要同步中文年报财务库，移除已删除或不再符合条件的文件")
    parser.add_argument("--pdf-dir", type=Path, default=DATA_DIR, help="完整的中文年报目录，非增量文件夹")
    parser.add_argument("--db", type=Path, help="SQLite 文件，默认为 INDEX_DIR/finance.sqlite3")
    args = parser.parse_args()
    store = FinanceStore(args.db)
    summary = store.sync(args.pdf_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["facts"]:
        raise SystemExit("财务库为空，请核对 PDF 目录、命名及表格格式。")


if __name__ == "__main__":
    main()
