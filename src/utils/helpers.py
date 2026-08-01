"""
工具函数模块
============
提供日志、文本清理、计时等基础辅助功能。
所有其他模块都可以从这里导入工具函数。
"""

import logging
import re
import time
import hashlib
from pathlib import Path
from functools import wraps

from src.config import LOG_DIR


def get_logger(name: str) -> logging.Logger:
    """
    获取一个配置好的 logger。

    参数:
        name: 模块名（如 "pdf_loader"、"chunking"）

    返回:
        配置好的 Logger 实例，同时输出到控制台和日志文件

    用法:
        from src.utils.helpers import get_logger
        logger = get_logger("my_module")
        logger.info("开始处理...")
    """
    logger = logging.getLogger(name)

    # 避免重复添加 handler（多次调用时）
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # 控制台输出：只显示 INFO 及以上级别
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_fmt)

    # 文件输出：记录所有级别（DEBUG 用于排查问题）
    log_file = LOG_DIR / f"{name}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s (%(filename)s:%(lineno)d): %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def clean_text(text: str) -> str:
    """
    清理 PDF 提取出的原始文本。

    年报 PDF 提取的文本常见问题：
    - 多余的空格和换行
    - 页眉页脚混入正文
    - 特殊字符（如全角空格、零宽字符）

    参数:
        text: 原始文本

    返回:
        清理后的文本
    """
    if not text:
        return ""

    # 去除零宽字符和不可见控制字符（保留换行和制表符）
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff]', '', text)

    # 全角空格转半角
    text = text.replace('\u3000', ' ')

    # 连续多个空格合并为一个
    text = re.sub(r' {2,}', ' ', text)

    # 连续多个空行合并为一个
    text = re.sub(r'\n{3,}', '\n\n', text)

    # 去除行首行尾空格
    text = text.strip()

    return text


def compute_file_sha1(file_path: str | Path) -> str:
    """
    计算文件的 SHA1 哈希值。

    Enterprise RAG Challenge 的评测格式要求用 PDF 的 SHA1 作为引用标识。

    参数:
        file_path: 文件路径

    返回:
        SHA1 十六进制字符串（40位）
    """
    sha1 = hashlib.sha1()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):  # 分块读取，大文件不会撑爆内存
            sha1.update(chunk)
    return sha1.hexdigest()


def truncate_text(text: str, max_chars: int = 200) -> str:
    """
    截断文本用于日志输出（避免日志太长）。

    参数:
        text: 原始文本
        max_chars: 最大字符数

    返回:
        截断后的文本（超长时末尾加 ...）
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"... (共{len(text)}字符)"


def timer(func):
    """
    计时装饰器：测量函数执行耗时并打印日志。

    用法:
        @timer
        def slow_function():
            ...

    输出:
        [INFO] slow_function 执行耗时: 3.21s
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"[⏱️] {func.__name__} 执行耗时: {elapsed:.2f}s")
        return result
    return wrapper


def ensure_dir(path: str | Path) -> Path:
    """
    确保目录存在，不存在则创建。

    参数:
        path: 目录路径

    返回:
        Path 对象
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
