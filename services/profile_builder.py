"""
profile_builder.py  –  consolidate extracted CV text into a BaseProfile

Key improvements over the original:
  - Language detection is now "soft": bilingual CVs keep mixed lines
    rather than silently dropping them
  - Section extraction uses a much larger window (40 lines) and a
    two-pass approach (anchor → scan until next major heading)
  - JSON parsing retries with progressive fallback
  - AI prompt tightened: explicit output schema + "do not invent" rules
  - Deduplication is semantic (normalised lowercase) not pointer equality
"""

from __future__ import annotations

import json
import re
from typing import Callable, Iterable, List, Optional, Tuple

from models.schemas import BaseProfile, Contact, EducationItem, ExperienceItem, ProjectItem
from services.ai_client import complete_json
from services.language_utils import detect_text_language


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SKILL_KEYWORDS = [
    "product management", "product strategy", "go-to-market", "roadmap",
    "user research", "data analysis", "sql", "python", "figma", "a/b testing",
    "experimentation", "stakeholder management", "agile", "scrum", "growth",
    "machine learning", "ai", "llm", "analytics", "tableau", "power bi",
    "excel", "jira", "confluence", "notion", "amplitude", "mixpanel",
    "google analytics", "looker", "dbt", "spark", "java", "typescript",
    "react", "node.js", "api", "rest", "docker", "kubernetes", "aws", "gcp",
    "azure", "product roadmap", "okr", "kpi", "p&l", "b2b", "b2c", "saas",
]

LANGUAGE_KEYWORDS = [
    "english", "chinese", "mandarin", "cantonese", "danish", "french",
    "german", "spanish", "japanese", "korean",
    "中文", "英文", "英语", "粤语", "丹麦语", "普通话", "法语", "日语",
]

EDUCATION_MARKERS = [
    "education", "academic", "university", "college", "master", "bachelor",
    "mba", "phd", "m.sc", "b.sc", "b.a", "m.a",
    "学历", "教育", "学院", "大学", "本科", "硕士", "博士", "学位",
]

EXPERIENCE_MARKERS = [
    "experience", "employment", "work history", "career", "professional",
    "positions held", "work experience",
    "工作经历", "实习经历", "职业经历", "工作经验", "实习经验",
]

PROJECT_MARKERS = [
    "project", "selected projects", "key projects", "portfolio",
    "项目经历", "项目经验", "研究项目",
]

# Any of these appearing at the start of a line signals a *new* section
# (used to terminate section-scanning)
ALL_SECTION_MARKERS = EDUCATION_MARKERS + EXPERIENCE_MARKERS + PROJECT_MARKERS + [
    "skills", "languages", "awards", "publications", "certifications",
    "volunteer", "interests", "references", "summary", "profile", "objective",
    "技能", "语言", "奖项", "出版", "证书", "兴趣", "个人简介",
]


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _unique(values: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    result: List[str] = []
    for v in values:
        v = v.strip()
        k = v.lower()
        if v and k not in seen:
            seen.add(k)
            result.append(v)
    return result


def _normalise_text_key(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[•▪►✓✔◆\-–—_:;,.|/（）()【】\[\]]+", "", text)
    return text


def _dedupe_bullets(values: Iterable[str], *, max_items: int | None = None) -> List[str]:
    result: List[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = re.sub(r"^[\s\-•*▪►✓✔◆\t]+", "", (value or "").strip())
        if len(cleaned) < 8:
            continue
        key = _normalise_text_key(cleaned)
        if not key or key in seen:
            continue
        # Skip near-duplicates where one bullet is mostly contained in another.
        if any(key in existing or existing in key for existing in seen if min(len(existing), len(key)) >= 18):
            continue
        seen.add(key)
        result.append(cleaned)
        if max_items is not None and len(result) >= max_items:
            break
    return result


def _dedupe_experience_items(items: List[ExperienceItem]) -> List[ExperienceItem]:
    merged: List[ExperienceItem] = []
    index_by_key: dict[str, int] = {}
    for item in items:
        title = (item.title or "").strip()
        company = (item.company or "").strip()
        key = _normalise_text_key(f"{title}|{company}")
        if key and key in index_by_key:
            current = merged[index_by_key[key]]
            current.bullets = _dedupe_bullets(list(current.bullets or []) + list(item.bullets or []), max_items=10)
            if not current.start_date:
                current.start_date = item.start_date
            if not current.end_date:
                current.end_date = item.end_date
            if not current.company:
                current.company = item.company
            continue

        item.bullets = _dedupe_bullets(item.bullets or [], max_items=10)
        merged.append(item)
        if key:
            index_by_key[key] = len(merged) - 1
    return [item for item in merged if item.title or item.company or item.bullets]


def _dedupe_project_items(items: List[ProjectItem]) -> List[ProjectItem]:
    merged: List[ProjectItem] = []
    index_by_key: dict[str, int] = {}
    for item in items:
        name = (item.name or "").strip()
        context = (item.context or "").strip()
        key = _normalise_text_key(name or context)
        if key and key in index_by_key:
            current = merged[index_by_key[key]]
            current.bullets = _dedupe_bullets(list(current.bullets or []) + list(item.bullets or []), max_items=8)
            if not current.context:
                current.context = item.context
            continue

        item.bullets = _dedupe_bullets(item.bullets or [], max_items=8)
        merged.append(item)
        if key:
            index_by_key[key] = len(merged) - 1
    return [item for item in merged if item.name or item.context or item.bullets]


def _finalise_profile(profile: BaseProfile) -> BaseProfile:
    profile.skills = _unique(profile.skills or [])
    profile.languages = _unique(profile.languages or [])
    profile.experience = _dedupe_experience_items(profile.experience or [])
    profile.projects = _dedupe_project_items(profile.projects or [])
    profile.raw_materials = _unique(profile.raw_materials or [])[:150]
    return profile


def _contains_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def _line_has_english(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]{3,}", text))


def _default_headline(language: str) -> str:
    return (
        "基于多份职业材料整合出的基础职业档案"
        if language == "zh"
        else "Master career profile consolidated from uploaded materials"
    )


def _default_name(language: str) -> str:
    return "候选人姓名" if language == "zh" else "Candidate Name"


# ---------------------------------------------------------------------------
# Language handling
# ---------------------------------------------------------------------------

def _classify_line(line: str) -> str:
    """Return 'zh', 'en', or 'mixed'."""
    has_zh = _contains_chinese(line)
    has_en = _line_has_english(line)
    if has_zh and has_en:
        return "mixed"
    if has_zh:
        return "zh"
    if has_en:
        return "en"
    return "neutral"  # numbers, punctuation only


def _detect_document_language(lines: List[str]) -> str:
    """
    Determine the primary language of the document.
    Returns 'zh', 'en', or 'bilingual'.
    """
    zh_count = en_count = 0
    for line in lines[:200]:
        code = _classify_line(line)
        if code == "zh":
            zh_count += 1
        elif code == "en":
            en_count += 1
        elif code == "mixed":
            zh_count += 1
            en_count += 1

    if zh_count == 0 and en_count == 0:
        return "en"
    ratio = zh_count / (zh_count + en_count + 1e-9)
    if ratio > 0.6:
        return "zh"
    if ratio < 0.3:
        return "en"
    return "bilingual"


def _filter_lines_for_language(lines: List[str], language: str) -> List[str]:
    """
    Soft filter: for a monolingual target language keep zh/en/mixed/neutral
    lines that contain the target.  For 'bilingual' keep everything.

    This is much less aggressive than the original – we never drop mixed
    lines outright.
    """
    if language == "bilingual":
        return lines

    filtered: List[str] = []
    for line in lines:
        code = _classify_line(line)
        if code == "neutral":
            filtered.append(line)
        elif code == "mixed":
            filtered.append(line)          # always keep bilingual lines
        elif code == language:
            filtered.append(line)
        # opposite-language lines are dropped but ONLY if they are clearly
        # monolingual (no mixing)

    # If filtering removed > 60% of lines, fall back to keeping everything
    if len(filtered) < 0.4 * len(lines):
        return lines
    return filtered


# ---------------------------------------------------------------------------
# Text sanitisation
# ---------------------------------------------------------------------------

def _sanitize_lines(combined_text: str) -> List[str]:
    """
    Remove artefacts injected by the file-combining pipeline (separators,
    filenames, source labels) and light deduplication.
    """
    lines: List[str] = []
    seen: set[str] = set()

    for raw in combined_text.splitlines():
        line = " ".join(raw.strip().split())
        if not line:
            continue

        lower = line.lower()

        # Strip pipeline wrapper markers
        if re.match(r"^=+$", line):
            continue
        if any(lower.startswith(tok) for tok in [
            "source material", "supporting material",
            "user notes", "tailoring notes", "primary resume source",
            "=== ", "--- ",
        ]):
            continue

        # Strip filenames
        if any(lower.endswith(ext) for ext in [".pdf", ".docx", ".txt"]):
            continue

        # Single-char or pure decoration
        if len(line) <= 1:
            continue
        if re.fullmatch(r"[=\-_*·•|#~^]{2,}", line):
            continue

        # Deduplicate (short lines only – long bullets can look similar
        # but carry unique data)
        if len(line) < 100:
            key = lower
            if key in seen:
                continue
            seen.add(key)

        lines.append(line)

    return lines


# ---------------------------------------------------------------------------
# Section extraction
# ---------------------------------------------------------------------------

def _is_section_start(line: str, markers: List[str]) -> bool:
    lower = line.lower()
    return any(re.search(r"\b" + re.escape(m) + r"\b", lower) for m in markers)


def _is_any_major_section(line: str) -> bool:
    return _is_section_start(line, ALL_SECTION_MARKERS)


def _extract_section(
    lines: List[str],
    markers: List[str],
    *,
    max_lines: int = 40,
    stop_on_new_section: bool = True,
) -> List[str]:
    """
    Two-pass section extractor.
    1. Find the first line matching *markers*.
    2. Collect up to *max_lines* lines that follow, stopping early when a
       *different* major section heading is encountered.
    """
    collected: List[str] = []
    inside = False

    for i, line in enumerate(lines):
        if not inside:
            if _is_section_start(line, markers):
                inside = True
            continue

        # We are inside the section
        if stop_on_new_section and _is_any_major_section(line):
            # Check it's not the SAME type of marker (e.g. second employer)
            if not _is_section_start(line, markers):
                break

        collected.append(line)
        if len(collected) >= max_lines:
            break

    return collected


def _extract_all_sections(
    lines: List[str],
    markers: List[str],
    *,
    max_lines: int = 40,
) -> List[str]:
    """Like _extract_section but keeps scanning for multiple occurrences."""
    all_collected: List[str] = []
    inside = False
    count = 0

    for line in lines:
        if _is_section_start(line, markers):
            inside = True
            count = 0
            continue

        if inside:
            if _is_any_major_section(line) and not _is_section_start(line, markers):
                inside = False
                continue
            all_collected.append(line)
            count += 1
            if count >= max_lines:
                inside = False

    return all_collected


# ---------------------------------------------------------------------------
# Field extractors
# ---------------------------------------------------------------------------

def _find_name(lines: List[str], language: str) -> str:
    for line in lines[:15]:
        if "@" in line:
            continue
        if re.search(r"\d{4}", line):   # year → likely a date, not a name
            continue
        if len(line) > 50:
            continue
        # Must contain at least one alphabetic or CJK character
        if not re.search(r"[A-Za-z\u4e00-\u9fff]", line):
            continue
        return line
    return _default_name(language)


def _find_contact(text: str) -> dict:
    email_m = re.search(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+", text)
    phone_m = re.search(
        r"(\+?\d[\d\s()\-\.]{7,}\d)",
        text,
    )
    linkedin_m = re.search(
        r"(https?://)?(www\.)?linkedin\.com/[^\s)\]>]+",
        text,
        re.IGNORECASE,
    )
    github_m = re.search(
        r"(https?://)?(www\.)?github\.com/[^\s)\]>]+",
        text,
        re.IGNORECASE,
    )
    # Location: look for City, Country or City, ST patterns
    location_m = re.search(
        r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)*),\s*([A-Z]{2}|[A-Z][a-z]+)\b",
        text,
    )
    return {
        "email": email_m.group(0) if email_m else "",
        "phone": phone_m.group(0).strip() if phone_m else "",
        "linkedin": linkedin_m.group(0) if linkedin_m else "",
        "github": github_m.group(0) if github_m else "",
        "location": location_m.group(0) if location_m else "",
    }


def _find_keywords(text: str, keywords: List[str]) -> List[str]:
    lower = text.lower()
    result = []
    for kw in keywords:
        if kw.lower() in lower:
            # Preserve original capitalisation
            result.append(kw.title() if not _contains_chinese(kw) else kw)
    return _unique(result)


def _pick_bullets(lines: List[str], *, limit: int, min_length: int = 20) -> List[str]:
    bullets: List[str] = []
    for line in lines:
        cleaned = re.sub(r"^[\s\-•*▪►✓✔◆\t]+", "", line)
        if len(cleaned) < min_length:
            continue
        bullets.append(cleaned)
        if len(bullets) >= limit:
            break
    return _dedupe_bullets(bullets, max_items=limit)


def _extract_education(lines: List[str]) -> List[EducationItem]:
    section = _extract_all_sections(lines, EDUCATION_MARKERS, max_lines=30)
    items: List[EducationItem] = []

    # Each line that contains an education keyword is an institution line
    for line in section:
        lower = line.lower()
        is_inst = any(k in lower for k in EDUCATION_MARKERS)
        if is_inst:
            items.append(EducationItem(details=line))
            if len(items) >= 6:
                break

    if not items:
        # Fallback: grab any line mentioning degree keywords anywhere
        for line in lines:
            lower = line.lower()
            if any(k in lower for k in EDUCATION_MARKERS) and len(line) > 15:
                items.append(EducationItem(details=line))
                if len(items) >= 6:
                    break

    return items


def _extract_experience(lines: List[str], *, limit: int = 12) -> List[str]:
    section = _extract_all_sections(lines, EXPERIENCE_MARKERS, max_lines=60)
    bullets = _pick_bullets(section, limit=limit)
    if not bullets:
        # Fallback to general lines if section extraction found nothing
        bullets = _pick_bullets(lines, limit=limit)
    return bullets


def _extract_projects(lines: List[str], *, limit: int = 10) -> List[str]:
    section = _extract_all_sections(lines, PROJECT_MARKERS, max_lines=50)
    bullets = _pick_bullets(section, limit=limit)
    if not bullets:
        bullets = _pick_bullets(lines[max(0, len(lines)//3):], limit=limit)
    return bullets


# ---------------------------------------------------------------------------
# Profile assembly
# ---------------------------------------------------------------------------

def _build_local_profile(lines: List[str], language: str) -> BaseProfile:
    is_zh = language == "zh"
    source_text = "\n".join(lines)

    exp_bullets = _extract_experience(lines, limit=12)
    proj_bullets = _extract_projects(lines, limit=10)

    return BaseProfile(
        name=_find_name(lines, language),
        headline=_default_headline(language),
        summary=" ".join(lines[:12])[:1500],
        contact=Contact(**_find_contact(source_text)),
        skills=_find_keywords(source_text, SKILL_KEYWORDS),
        languages=_find_keywords(source_text, LANGUAGE_KEYWORDS),
        education=_extract_education(lines),
        experience=[
            ExperienceItem(
                title="经历亮点" if is_zh else "Experience Highlights",
                company="",
                bullets=exp_bullets,
            )
        ],
        projects=[
            ProjectItem(
                name="项目经历" if is_zh else "Selected Projects",
                context="",
                bullets=proj_bullets,
            )
        ],
        raw_materials=lines[:150],
    )


def _enrich_profile(profile: BaseProfile, lines: List[str], language: str) -> BaseProfile:
    """Patch any blank fields using heuristic extraction."""
    source_text = "\n".join(lines)
    is_zh = language == "zh"

    contact_dict = _find_contact(source_text)
    if not profile.contact.email:
        profile.contact.email = contact_dict["email"]
    if not profile.contact.phone:
        profile.contact.phone = contact_dict["phone"]
    if not profile.contact.linkedin:
        profile.contact.linkedin = contact_dict["linkedin"]

    if not profile.skills:
        profile.skills = _find_keywords(source_text, SKILL_KEYWORDS)
    if not profile.languages:
        profile.languages = _find_keywords(source_text, LANGUAGE_KEYWORDS)
    if not profile.education:
        profile.education = _extract_education(lines)
    if not profile.summary:
        profile.summary = " ".join(lines[:12])[:1500]

    # Supplement thin experience/project bullets
    fallback_exp = _extract_experience(lines, limit=12)
    fallback_proj = _extract_projects(lines, limit=10)

    if not profile.experience:
        profile.experience = [
            ExperienceItem(
                title="经历亮点" if is_zh else "Experience Highlights",
                company="",
                bullets=fallback_exp,
            )
        ]
    else:
        for item in profile.experience:
            if len(item.bullets) < 3:
                extra = [b for b in fallback_exp if b not in item.bullets]
                item.bullets = _dedupe_bullets(item.bullets + extra, max_items=10)
            # Scrub placeholder company names
            if item.company and re.search(
                r"consolidated|整合|上传材料|uploaded", item.company, re.IGNORECASE
            ):
                item.company = ""

    if not profile.projects:
        profile.projects = [
            ProjectItem(
                name="项目经历" if is_zh else "Selected Projects",
                context="",
                bullets=fallback_proj,
            )
        ]
    else:
        for item in profile.projects:
            if re.search(
                r"uploaded materials|tailor|整合|上传材料", item.context or "", re.IGNORECASE
            ):
                item.context = ""
            if len(item.bullets) < 3:
                extra = [b for b in fallback_proj if b not in item.bullets]
                item.bullets = _dedupe_bullets(item.bullets + extra, max_items=8)

    profile.raw_materials = _unique((profile.raw_materials or []) + lines[:150])[:150]
    return _finalise_profile(profile)


# ---------------------------------------------------------------------------
# AI-assisted build
# ---------------------------------------------------------------------------

_OUTPUT_SCHEMA = """\
{
  "name": "Full name (string)",
  "headline": "One-line professional title (string)",
  "summary": "2-4 sentence professional summary (string)",
  "contact": {
    "email": "",
    "phone": "",
    "location": "",
    "linkedin": "",
    "github": ""
  },
  "education": [
    {"details": "Degree, Institution, Year (string)"}
  ],
  "experience": [
    {
      "title": "Job title",
      "company": "Company name",
      "start_date": "Start",
      "end_date": "End",
      "bullets": ["Concrete achievement 1", "Concrete achievement 2"]
    }
  ],
  "projects": [
    {
      "name": "Project name",
      "context": "One-line context (optional)",
      "bullets": ["What was done", "Outcome / impact"]
    }
  ],
  "skills": ["skill1", "skill2"],
  "languages": ["Language (level)"],
  "raw_materials": []
}"""


def _safe_parse_profile(raw: str | dict | None) -> Optional[BaseProfile]:
    """Try multiple strategies to get a valid BaseProfile from AI output."""
    if raw is None:
        return None

    if isinstance(raw, dict):
        payload = raw
    else:
        # Strip markdown code fences
        text = re.sub(r"```(?:json)?", "", str(raw)).strip()
        # Extract JSON object if surrounded by prose
        m = re.search(r"\{[\s\S]+\}", text)
        if not m:
            return None
        try:
            payload = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None

    try:
        if hasattr(BaseProfile, "model_validate"):
            return BaseProfile.model_validate(payload)
        return BaseProfile(**payload)
    except Exception:
        return None


def build_base_profile_from_text(combined_text: str, language: str = "en") -> BaseProfile:
    """Pure heuristic profile build (no AI call)."""
    raw_lines = _sanitize_lines(combined_text)
    lines = _filter_lines_for_language(raw_lines, language)
    profile = _build_local_profile(lines, language)
    return _finalise_profile(_enrich_profile(profile, lines, language))


def build_base_profile_with_ai(combined_text: str, language: str = "en") -> BaseProfile:
    """
    Build profile using heuristics, then refine with an AI call.

    The language parameter should be 'zh', 'en', or 'bilingual'.
    """
    raw_lines = _sanitize_lines(combined_text)
    lines = _filter_lines_for_language(raw_lines, language)
    local_profile = _build_local_profile(lines, language)

    # Prepare evidence for the AI
    evidence_lines = [f"- {l}" for l in lines if len(l) >= 15][:120]
    evidence_text = "\n".join(evidence_lines)

    try:
        local_json = (
            local_profile.model_dump_json(indent=2)
            if hasattr(local_profile, "model_dump_json")
            else local_profile.json(indent=2)
        )
    except Exception:
        local_json = "{}"

    if language == "zh":
        output_lang_instruction = "Output must be entirely in Simplified Chinese."
    elif language == "bilingual":
        output_lang_instruction = (
            "Output bilingual where appropriate: use English for international "
            "proper nouns (company names, tools, degrees) and Chinese for "
            "descriptions and summaries."
        )
    else:
        output_lang_instruction = "Output must be entirely in English."

    system_prompt = (
        "You are an expert resume analyst. Your job is to consolidate career "
        "materials into a single structured master profile. Rules:\n"
        "1. Preserve every concrete fact (company name, date, metric, degree).\n"
        "2. Never invent information not present in the evidence.\n"
        "3. Remove file names, pipeline markers, and meta-commentary.\n"
        "4. Produce clean, reader-ready text – no placeholders.\n"
        f"5. {output_lang_instruction}\n"
        "6. Return ONLY the JSON object – no markdown fences, no prose."
    )

    user_prompt = (
        f"Improve this draft profile using the evidence below.\n\n"
        f"Required output schema:\n{_OUTPUT_SCHEMA}\n\n"
        f"Draft profile (may have gaps):\n{local_json}\n\n"
        f"Evidence from uploaded documents (use this to fill / correct the draft):\n"
        f"{evidence_text}\n\n"
        f"Full extracted text (for context, use sparingly):\n"
        f"{combined_text[:25000]}"
    )

    payload = complete_json(system_prompt, user_prompt)
    ai_profile = _safe_parse_profile(payload)

    if ai_profile is None:
        # AI call failed or returned unparseable data → return enriched local
        return _finalise_profile(_enrich_profile(local_profile, lines, language))

    return _finalise_profile(_enrich_profile(ai_profile, lines, language))


# ---------------------------------------------------------------------------
# Auto-detect language and build
# ---------------------------------------------------------------------------

def auto_build_profile(combined_text: str, use_ai: bool = True) -> Tuple[str, BaseProfile]:
    """
    Detect the document language and build a profile.

    Returns (detected_language, profile).
    detected_language is one of 'zh', 'en', 'bilingual'.
    """
    raw_lines = _sanitize_lines(combined_text)
    language = _detect_document_language(raw_lines)

    if use_ai:
        profile = build_base_profile_with_ai(combined_text, language)
    else:
        profile = build_base_profile_from_text(combined_text, language)

    return language, profile
