"""
PDF 加载与解析模块
==================
对外暴露 PDFLoader 类和便捷函数。

两种使用方式：
1. 首次解析（Phase 2）：
    loader = PDFLoader()
    loader.process_and_save_all()  # 解析所有 PDF → 存 JSON 到 data/processed/

2. 后续读取（Phase 3+ 切片/向量化阶段）：
    all_docs = PDFLoader.load_all_from_json()  # 直接读 JSON，秒级完成
"""

from src.pdf_loader.loader import (
    PDFLoader,
    PageDocument,
    load_single_pdf,
    load_all_pdfs,
)

__all__ = ["PDFLoader", "PageDocument", "load_single_pdf", "load_all_pdfs"]
