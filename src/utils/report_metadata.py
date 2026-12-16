"""Identify an explicitly named report year in Chinese file names or questions."""

import re
from unicodedata import normalize


_REPORT_YEAR = re.compile(
    r"(?<!\d)((?:19|20)\d{2})\s*年\s*(?:的\s*)?(?:年\s*)?"
    r"(?:(?:度)?报告(?!\s*期)|报(?!\s*[告表名考送到销酬税]))"
)
_YEAR_LIST_PREFIX = re.compile(
    r"(?<!\d)(?:19|20)\d{2}\s*(?:年\s*)?(?:和|与|及|以及|至|到|[、,~/—–-])\s*$"
)


def split_report_year(text: str) -> tuple[str, str]:
    """Return a shared report year and the question with these mentions removed."""
    text = normalize("NFKC", text)
    mentions = list(_REPORT_YEAR.finditer(text))
    years = {mention[1] for mention in mentions}
    if len(years) != 1 or any(_YEAR_LIST_PREFIX.search(text[:mention.start()]) for mention in mentions):
        return "", text
    return next(iter(years)), _REPORT_YEAR.sub(" ", text)


def explicit_report_year(text: str) -> str:
    """Return the named report year, leaving ambiguous or unnamed years empty."""
    return split_report_year(text)[0]
