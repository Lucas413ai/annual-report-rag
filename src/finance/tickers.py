"""Read A-share identifiers from a verified report, never from model output."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha1
from pathlib import Path
import re
from unicodedata import normalize

from src.pdf_loader.admission import PDF_LOCK


@dataclass(frozen=True)
class Ticker:
    company: str
    code: str
    digest: str
    filename: str
    year: int
    page: int
    row: str


@lru_cache(maxsize=64)
def read_ticker(path: Path, digest: str, company: str, year: int):
    """Require the short name and six-digit code together in one labelled table row."""
    import pymupdf

    short = re.escape(normalize("NFKC", company))
    label = r"(?:股票|公司|证券)"
    code = label + r"代码\s*:?\s*(?P<code>[0-9]{6})(?!\d)"
    name = label + rf"简称\s*:?\s*{short}(?![a-z0-9])"
    patterns = [re.compile(expr, re.I) for expr in (code + r"\s*" + name, name + r"\s*" + code)]
    raw = path.read_bytes()
    if sha1(raw).hexdigest() != digest:
        return None
    with PDF_LOCK, pymupdf.open(stream=raw, filetype="pdf") as doc:
        for page_index in range(min(32, len(doc))):
            original = " ".join(doc[page_index].get_text().split())
            text = normalize("NFKC", original)
            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    return Ticker(company, match["code"], digest, path.name, year, page_index,
                                  original[match.start():match.end()] if len(original) == len(text) else match[0])
    return None
