import re
from typing import Literal

LanguageCode = Literal["zh", "en", "mixed", "unknown"]


def detect_text_language(text: str) -> LanguageCode:
    if not text or not text.strip():
        return "unknown"

    sample = text[:4000]
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", sample))
    english_chars = len(re.findall(r"[A-Za-z]", sample))

    if chinese_chars == 0 and english_chars == 0:
        return "unknown"
    if chinese_chars > 0 and english_chars == 0:
        return "zh"
    if english_chars > 0 and chinese_chars == 0:
        return "en"
    if chinese_chars >= english_chars * 0.35:
        return "mixed"
    return "en"


def normalize_target_language(value: str | None) -> str:
    if value in {"zh", "en", "mixed"}:
        return value
    return "auto"


def language_label(code: str) -> str:
    return {
        "zh": "中文",
        "en": "English",
        "mixed": "中英混合",
        "unknown": "未知",
        "auto": "自动",
    }.get(code, code)
