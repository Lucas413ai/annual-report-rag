"""Read-only annual-report tools and per-request evidence bookkeeping."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from decimal import Decimal, DecimalException, Subnormal, localcontext
from functools import lru_cache
import hashlib
from pathlib import Path
import re

from src.pdf_loader.admission import PDF_LOCK, check_report_pdf


REPORT_ID = re.compile(r"[0-9a-f]{40}", re.IGNORECASE)
NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,2})?")
YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
EVIDENCE_NUMBER = re.compile(r"(?<![\d.])(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d{1,2})?(?![\d.])")
UNIT_FACTORS = frozenset({Decimal(1), *(Decimal(10) ** n for n in (2, 3, 4, 6, 8, 9, 12))})
MAX_EVIDENCE = 48
MAX_EVIDENCE_CHARS = 24_000
MAX_SEARCH_HITS = 6
MAX_REPORTS = 24
MAX_TEXT_CHARS = 1_500
MAX_PAGE_CHARS = 4_000


def _tool(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


FINANCE_TOOL = _tool(
    "lookup_financials",
    "Read a Chinese company's annual figure in CNY. Use a short company name, "
    "the fiscal year and the exact field name. Use 0 for report_year unless a "
    "particular annual report edition is requested.",
    {"company": {"type": "string", "maxLength": 80},
     "year": {"type": "integer"}, "report_year": {"type": "integer"},
     "metric": {"type": "string", "enum": [
         "营业收入", "归母净利润", "扣非归母净利润", "合并净利润", "经营现金流净额", "总资产", "归母净资产"]}},
)

TOOLS = [
    _tool(
        "search_reports",
        "Find annual-report evidence for a specific company, period and metric. "
        "Include the company and period in every query, including follow-ups.",
        {"query": {"type": "string", "minLength": 1, "maxLength": 1000}},
    ),
    _tool(
        "lookup_reports",
        "Look up report metadata by company, year or report SHA-1. "
        "Use an empty query to list reports in the current collection.",
        {"query": {"type": "string", "maxLength": 200}},
    ),
    _tool(
        "read_report_page",
        "Read a page of a report using a report SHA-1 from the current collection "
        "and a zero-based PDF page index.",
        {
            "report_id": {"type": "string", "pattern": "^[0-9a-fA-F]{40}$"},
            "page_index": {"type": "integer", "minimum": 0},
        },
    ),
    _tool(
        "calculate",
        "Evaluate +, -, *, / and parentheses using the exact values found in report "
        "evidence. Name the evidence IDs for all document-based inputs. Express "
        "percentage changes explicitly, such as (120-100)/100*100.",
        {
            "expression": {"type": "string", "minLength": 1, "maxLength": 160},
            "evidence_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 12,
            },
        },
    ),
]


class InvalidToolArguments(ValueError):
    """The requested tool cannot run with the given arguments."""


def _eval_number(node: ast.AST, expression: str, operands: set[Decimal]) -> Decimal:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(expression, node)
        if literal and NUMBER.fullmatch(literal):
            value = Decimal(literal)
            if abs(value.adjusted()) <= 30 and len(value.as_tuple().digits) <= 34:
                operands.add(value)
                return value
    elif isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.UAdd):
            return _eval_number(node.operand, expression, operands)
        if isinstance(node.op, ast.USub):
            return -_eval_number(node.operand, expression, operands)
    elif isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            raise InvalidToolArguments("Use only +, -, *, / and parentheses.")
        left = _eval_number(node.left, expression, operands)
        right = _eval_number(node.right, expression, operands)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    raise InvalidToolArguments("Use only bounded decimal literals and arithmetic.")


def calculate(expression: str, evidence_texts: list[str] | None = None) -> str:
    """Evaluate bounded decimal arithmetic without Python evaluation."""
    if not isinstance(expression, str) or not 0 < len(expression.strip()) <= 160:
        raise InvalidToolArguments("Supply an arithmetic expression of at most 160 characters.")
    expression = expression.strip()
    if not re.fullmatch(r"[0-9.eE+\-*/() \t]+", expression):
        raise InvalidToolArguments("Use only bounded decimal literals and arithmetic.")
    try:
        with localcontext() as context:
            context.prec = 34
            context.Emax = 30
            context.Emin = -30
            context.traps[Subnormal] = True
            operands: set[Decimal] = set()
            result = _eval_number(ast.parse(expression, mode="eval").body, expression, operands)
            if not result.is_finite() or abs(result.adjusted()) > 30:
                raise InvalidToolArguments("The numeric result is outside the supported range.")
            if evidence_texts is not None:
                _validate_operands(operands, evidence_texts)
            return format(result.normalize(), "f") if result else "0"
    except (SyntaxError, DecimalException, RecursionError) as error:
        raise InvalidToolArguments("The arithmetic is malformed, unbounded or divides by zero.") from error



def _validate_operands(operands: set[Decimal], evidence: list[str]) -> None:
    # Remove grouping separators while preserving decimal points and the original
    # magnitude. Unary signs are checked semantically by the answer verifier.
    values = set()
    for text in evidence:
        ungrouped = re.sub(r"(?<=\d)[,，]\s*(?=\d{3}(?!\d))", "", text)
        values.update(Decimal(match.group()) for match in EVIDENCE_NUMBER.finditer(ungrouped))
    if not operands.intersection(values) or operands - values - UNIT_FACTORS:
        raise InvalidToolArguments(
            "Use the exact values found in the cited passages and standard unit factors."
        )


@lru_cache(maxsize=256)
def _file_sha1(path: Path, size: int, modified_ns: int) -> str:
    sha1 = hashlib.sha1()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            sha1.update(chunk)
    return sha1.hexdigest()


def _matches(text: str, query: str) -> bool:
    return all(part in text for part in query.casefold().split())


@dataclass(frozen=True)
class Report:
    report_id: str
    path: Path
    company: str
    report_year: str | None


class ReportCatalog:
    """Bind model-supplied identifiers to files in one configured PDF directory."""

    def __init__(self, directory: Path | None):
        self.directory = directory.resolve() if directory else None
        self._reports = None

    def reports(self) -> dict[str, Report]:
        if self._reports is not None:
            return self._reports
        reports = {}
        if self.directory is None or not self.directory.is_dir():
            self._reports = reports
            return reports
        for path in sorted(self.directory.iterdir(), key=lambda item: item.name.casefold()):
            if path.suffix.casefold() != ".pdf":
                continue
            try:
                resolved = path.resolve(strict=True)
                if resolved.parent != self.directory or not resolved.is_file():
                    continue
                check_report_pdf(resolved)
                stat = resolved.stat()
                report_id = _file_sha1(resolved, stat.st_size, stat.st_mtime_ns)
                company = re.split(r"[：:]", path.stem, maxsplit=1)[0]
                years = set(YEAR.findall(path.stem)) if not REPORT_ID.fullmatch(path.stem) else set()
                year = next(iter(years)) if len(years) == 1 else None
                reports[report_id] = Report(report_id, resolved, company, year)
            except (OSError, ValueError):
                continue
        self._reports = reports
        return reports

    def lookup(self, query: str) -> tuple[list[Report], int]:
        if REPORT_ID.fullmatch(query):
            report = self.get(query)
            return ([report], 1) if report else ([], 0)
        results = []
        for report in self.reports().values():
            filename = report.path.stem
            if REPORT_ID.fullmatch(filename):
                filename = ""
            names = " ".join((report.company, filename, report.report_year or "")).casefold()
            if _matches(names, query):
                results.append(report)
        return results[:MAX_REPORTS], len(results)

    def get(self, report_id: str) -> Report | None:
        return self.reports().get(report_id.casefold())

    def read_page(self, report_id: str, page_index: int) -> tuple[Report, str]:
        import pymupdf as fitz

        report = self.get(report_id)
        if report is None:
            raise InvalidToolArguments("This report is not available in the current collection.")
        resolved = report.path.resolve(strict=True)
        if resolved != report.path or resolved.parent != self.directory:
            raise InvalidToolArguments("This report is not available in the current collection.")
        stat = resolved.stat()
        if _file_sha1(resolved, stat.st_size, stat.st_mtime_ns) != report.report_id:
            raise InvalidToolArguments("This report has changed. Retrieve its new identifier.")
        with PDF_LOCK, fitz.open(resolved) as pdf:
            if page_index >= len(pdf):
                raise InvalidToolArguments("The page index is outside the report.")
            page_text = pdf[page_index].get_text(sort=True).strip()
        return report, page_text[:MAX_PAGE_CHARS]


def _valid_pages(pages: list) -> list[int]:
    return sorted({page for page in pages if type(page) is int and page >= 0})


@dataclass
class EvidenceLedger:
    """Assign stable, request-local IDs to tool observations."""

    evidence: dict[str, dict] = field(default_factory=dict)
    calculations: dict[str, dict] = field(default_factory=dict)
    _by_source: dict[tuple, str] = field(default_factory=dict)
    _characters: int = 0

    def register(
        self, kind: str, report_id: str, company: str, pages: list[int],
        text: str, **metadata,
    ) -> dict | None:
        if not isinstance(report_id, str) or not REPORT_ID.fullmatch(report_id):
            return None
        if not isinstance(text, str) or not text.strip():
            return None
        if kind == "metadata":
            pages = []
        elif not pages:
            return None
        limit = MAX_PAGE_CHARS if kind == "page" else MAX_TEXT_CHARS
        text = text.strip()[:limit]
        report_id = report_id.lower()
        source = (kind, report_id, tuple(pages), text)
        existing = self._by_source.get(source)
        if existing:
            return self.evidence[existing]
        if len(self.evidence) >= MAX_EVIDENCE or self._characters + len(text) > MAX_EVIDENCE_CHARS:
            return None
        evidence_id = f"E{len(self.evidence) + 1}"
        record = {
            "id": evidence_id, "kind": kind, "pdf_sha1": report_id,
            "company": str(company or "")[:150], "page_indexes": pages, "text": text,
            **metadata,
        }
        self.evidence[evidence_id] = record
        self._by_source[source] = evidence_id
        self._characters += len(text)
        return record

    def from_search(self, contexts: list[dict]) -> list[dict]:
        evidence = []
        seen_ids = set()
        for block in contexts:
            report_id = block.get("file_sha1") or block.get("pdf_sha1")
            company = block.get("company", "")
            parent_pages = _valid_pages(block.get("page_nums") or [])
            if len(parent_pages) == 1:
                candidates = [(parent_pages, block.get("text"))]
            else:
                candidates = []
                for child in (block.get("hit_children") or [])[:2]:
                    pages = _valid_pages(child.get("page_nums") or [])
                    if pages:
                        candidates.append((pages, child.get("text")))
                if not candidates:
                    candidates = [(parent_pages, block.get("text"))]
            for pages, text in candidates:
                record = self.register("snippet", report_id, company, pages, text)
                if record and record["id"] not in seen_ids:
                    evidence.append(record)
                    seen_ids.add(record["id"])
                if len(evidence) >= MAX_SEARCH_HITS:
                    return evidence
        return evidence

    def add_calculation(self, expression: str, evidence_ids: list[str]) -> dict:
        if (not isinstance(evidence_ids, list) or not 1 <= len(evidence_ids) <= 12
                or any(not isinstance(key, str) or key not in self.evidence for key in evidence_ids)):
            raise InvalidToolArguments("Use IDs from the retrieved document passages for the inputs.")
        if any(self.evidence[key]["kind"] == "metadata" for key in evidence_ids):
            raise InvalidToolArguments("Calculate using snippets or original pages containing the values.")
        value = calculate(expression, [self.evidence[key]["text"] for key in evidence_ids])
        record = {
            "id": f"C{len(self.calculations) + 1}", "expression": expression,
            "result": value, "evidence_ids": list(dict.fromkeys(evidence_ids)),
        }
        self.calculations[record["id"]] = record
        return record


class ReportTools:
    def __init__(self, search, catalog: ReportCatalog, ledger: EvidenceLedger, financial_lookup=None):
        self.search = search
        self.catalog = catalog
        self.ledger = ledger
        self.financial_lookup = financial_lookup

    def execute(self, tool: str, arguments: dict) -> dict:
        if tool == "lookup_financials" and self.financial_lookup:
            if (set(arguments) != {"company", "year", "report_year", "metric"}
                    or type(arguments["year"]) is not int or type(arguments["report_year"]) is not int):
                raise InvalidToolArguments("Supply a company, fiscal year, metric and report year.")
            record = self.financial_lookup(
                self.ledger, self._query(arguments["company"], 80), arguments["year"],
                self._query(arguments["metric"], 40), arguments["report_year"] or None,
            )
            return {"status": "ok" if record else "empty", "evidence": [record] if record else []}

        if tool == "search_reports" and set(arguments) == {"query"}:
            query = self._query(arguments["query"], 1000)
            search_result = self.search(query)
            evidence = self.ledger.from_search(search_result.get("parent_contexts", []))
            return {"status": "ok" if evidence else "empty", "evidence": evidence}

        if tool == "lookup_reports" and set(arguments) == {"query"}:
            query = self._query(arguments["query"], 200, allow_empty=True)
            reports, match_count = self.catalog.lookup(query)
            evidence = []
            for report in reports:
                text = f"Company: {report.company}\nFile: {report.path.name}"
                if report.report_year:
                    text += f"\nReport year (from filename): {report.report_year}"
                record = self.ledger.register(
                    "metadata", report.report_id, report.company, [], text,
                    file_name=report.path.name, report_year=report.report_year,
                )
                if record:
                    evidence.append(record)
            return {
                "status": "ok" if evidence else "empty", "evidence": evidence,
                "match_count": match_count, "truncated": match_count > len(evidence),
            }

        if tool == "read_report_page" and set(arguments) == {"report_id", "page_index"}:
            report_id = arguments["report_id"]
            page_index = arguments["page_index"]
            if not isinstance(report_id, str) or not REPORT_ID.fullmatch(report_id):
                raise InvalidToolArguments("Supply a report SHA-1 identifier.")
            if type(page_index) is not int or page_index < 0:
                raise InvalidToolArguments("Supply a nonnegative integer page index.")
            report, text = self.catalog.read_page(report_id, page_index)
            record = self.ledger.register(
                "page", report.report_id, report.company, [page_index], text,
                file_name=report.path.name, report_year=report.report_year,
            )
            return {"status": "ok" if record else "empty", "evidence": [record] if record else []}

        if tool == "calculate" and set(arguments) == {"expression", "evidence_ids"}:
            result = self.ledger.add_calculation(arguments["expression"], arguments["evidence_ids"])
            return {"status": "ok", "calculation": result}

        raise InvalidToolArguments("Use one of the declared tools with its required arguments.")

    @staticmethod
    def _query(value, limit: int, allow_empty: bool = False) -> str:
        if not isinstance(value, str) or len(value) > limit:
            raise InvalidToolArguments(f"Limit the query to {limit} characters.")
        value = value.strip()
        if not value and not allow_empty:
            raise InvalidToolArguments("Supply a nonempty search query.")
        return value
