import json
from typing import Dict, List, Union

from services.ai_client import complete_json

KEYWORDS = [
    "product strategy",
    "product management",
    "roadmap",
    "stakeholder management",
    "user research",
    "data analysis",
    "sql",
    "python",
    "experimentation",
    "a/b testing",
    "growth",
    "go-to-market",
    "machine learning",
    "ai",
    "llm",
    "communication",
    "leadership",
]


def analyze_jd(jd_text: str) -> Dict[str, Union[str, List[str]]]:
    cleaned = jd_text.strip()
    lines = [line.lstrip(" -*\t") for line in cleaned.splitlines() if line.strip()]
    lower_text = cleaned.lower()

    matched_keywords = [keyword.title() for keyword in KEYWORDS if keyword in lower_text]
    responsibilities = []
    requirements = []

    for line in lines:
        lowered = line.lower()
        if any(marker in lowered for marker in ["respons", "you will", "what you'll do"]):
            responsibilities.append(line)
        elif any(marker in lowered for marker in ["require", "qualif", "what we're looking", "must have", "preferred"]):
            requirements.append(line)

    if not responsibilities:
        responsibilities = [line for line in lines[:5] if len(line) > 25]
    if not requirements:
        requirements = [line for line in lines[5:10] if len(line) > 25]

    return {
        "summary": cleaned[:500],
        "keywords": matched_keywords[:8],
        "responsibilities": responsibilities[:5],
        "requirements": requirements[:5],
    }


def analyze_jd_with_ai(jd_text: str) -> Dict[str, Union[str, List[str]]]:
    payload = complete_json(
        "You analyze job descriptions for resume tailoring.",
        "Analyze this JD and return JSON with keys summary, keywords, responsibilities, requirements. Keep keywords <= 8 and other lists <= 5.\n\n" + jd_text[:12000],
    )
    if not payload:
        return analyze_jd(jd_text)
    try:
        return {
            "summary": payload.get("summary", ""),
            "keywords": payload.get("keywords", [])[:8],
            "responsibilities": payload.get("responsibilities", [])[:5],
            "requirements": payload.get("requirements", [])[:5],
        }
    except Exception:
        return analyze_jd(jd_text)
