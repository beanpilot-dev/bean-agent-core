"""Response-language prompt helpers."""

import re

_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z'-]*\b")
_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_ACCOUNT_RE = re.compile(
    r"\b(?:Assets|Liabilities|Equity|Income|Expenses)(?::[^\s`'\",，。!！?？)）]+)+"
)
_PATH_RE = re.compile(r"(?:^|\s)(?:[\w.-]+/)+[\w.-]+")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_COMMODITY_RE = re.compile(r"\b[A-Z][A-Z0-9._-]{1,11}\b")


def detect_preferred_language(query: str) -> str:
    """Use only the latest request's prose. Do not infer language from ledger literals."""
    prose = query
    for pattern in (
        _FENCED_CODE_RE,
        _INLINE_CODE_RE,
        _ACCOUNT_RE,
        _PATH_RE,
        _DATE_RE,
        _COMMODITY_RE,
    ):
        prose = pattern.sub(" ", prose)
    if _HAN_RE.search(prose):
        return "zh-CN"
    if _LATIN_WORD_RE.search(prose):
        return "en"
    return "auto"


def response_language_instruction(preferred_language: str) -> str:
    if preferred_language == "zh-CN":
        instruction = "Respond in Simplified Chinese for natural-language prose."
    elif preferred_language == "en":
        instruction = "Respond in English for natural-language prose."
    else:
        instruction = "Respond in the dominant natural language of the user's latest request."
    return (
        f"{instruction} Preserve exact Beancount syntax, account names, commodities, file paths, "
        "tags, markdown code blocks, and machine-readable codes. Do not translate those literals."
    )
