import json
import re
from typing import Dict, List, Tuple, Union

from models.schemas import BaseProfile
from services.ai_client import complete_text


def _match_skills(profile: BaseProfile, jd_keywords: List[str]) -> List[str]:
    profile_skills = {skill.lower(): skill for skill in profile.skills}
    matched = []
    for keyword in jd_keywords:
        if keyword.lower() in profile_skills:
            matched.append(profile_skills[keyword.lower()])
    return matched or profile.skills[:6]


def _tokenise(text: str) -> List[str]:
    return re.findall(r"[A-Za-z]{3,}", (text or "").lower())


def _jd_terms(jd_analysis: Dict[str, Union[str, List[str]]], jd_text: str) -> List[str]:
    values: List[str] = []
    for key in ("keywords", "responsibilities", "requirements"):
        raw = jd_analysis.get(key, [])
        if isinstance(raw, list):
            values.extend(str(item) for item in raw)
    values.append(str(jd_analysis.get("summary", "")))
    values.append(jd_text[:3000])
    seen = []
    for token in _tokenise(" ".join(values)):
        if token not in seen:
            seen.append(token)
    return seen


def _score_text(text: str, terms: List[str]) -> int:
    lower = (text or "").lower()
    return sum(1 for term in terms if term in lower)


def _pick_relevant_experience(profile: BaseProfile, terms: List[str], *, limit: int = 2) -> List[Tuple[object, int]]:
    scored = []
    for item in profile.experience:
        haystack = " ".join([item.title or "", item.company or "", " ".join(item.bullets or [])])
        score = _score_text(haystack, terms)
        scored.append((item, score))
    scored.sort(key=lambda pair: (pair[1], len(pair[0].bullets or [])), reverse=True)
    return scored[:limit]


def _pick_relevant_projects(profile: BaseProfile, terms: List[str], *, limit: int = 2) -> List[Tuple[object, int]]:
    scored = []
    for item in profile.projects:
        haystack = " ".join([item.name or "", item.context or "", " ".join(item.bullets or [])])
        score = _score_text(haystack, terms)
        scored.append((item, score))
    scored.sort(key=lambda pair: (pair[1], len(pair[0].bullets or [])), reverse=True)
    return scored[:limit]


def _pick_best_bullets(bullets: List[str], terms: List[str], *, limit: int = 3) -> List[str]:
    ranked = sorted(
        bullets or [],
        key=lambda bullet: (_score_text(bullet, terms), len(bullet)),
        reverse=True,
    )
    chosen: List[str] = []
    seen: set[str] = set()
    for bullet in ranked:
        key = re.sub(r"\W+", "", bullet.lower())
        if not key or key in seen:
            continue
        seen.add(key)
        chosen.append(bullet)
        if len(chosen) >= limit:
            break
    return chosen


def _build_focused_profile(profile: BaseProfile, jd_analysis: Dict[str, Union[str, List[str]]], jd_text: str) -> dict:
    terms = _jd_terms(jd_analysis, jd_text)
    relevant_experience = []
    for item, score in _pick_relevant_experience(profile, terms):
        relevant_experience.append(
            {
                "title": item.title,
                "company": item.company,
                "start_date": item.start_date,
                "end_date": item.end_date,
                "relevance_score": score,
                "bullets": _pick_best_bullets(item.bullets or [], terms, limit=3),
            }
        )

    relevant_projects = []
    for item, score in _pick_relevant_projects(profile, terms):
        relevant_projects.append(
            {
                "name": item.name,
                "context": item.context,
                "relevance_score": score,
                "bullets": _pick_best_bullets(item.bullets or [], terms, limit=3),
            }
        )

    return {
        "name": profile.name,
        "headline": profile.headline,
        "summary": profile.summary,
        "contact": profile.contact.model_dump() if hasattr(profile.contact, "model_dump") else profile.contact.dict(),
        "skills": _match_skills(profile, jd_analysis.get("keywords", [])),
        "languages": profile.languages[:4],
        "education": [
            (
                item.model_dump()
                if hasattr(item, "model_dump")
                else item.dict()
            )
            for item in profile.education[:3]
        ],
        "relevant_experience": relevant_experience,
        "relevant_projects": relevant_projects,
    }


def generate_cv_draft(profile: BaseProfile, jd_analysis: Dict[str, Union[str, List[str]]], language: str = "en") -> str:
    matched_skills = _match_skills(profile, jd_analysis.get("keywords", []))
    is_zh = language == "zh"
    terms = _jd_terms(jd_analysis, "")

    experience_bullets = []
    for item, _ in _pick_relevant_experience(profile, terms):
        experience_bullets.extend([f"- {bullet}" for bullet in _pick_best_bullets(item.bullets or [], terms, limit=2)])

    project_bullets = []
    for item, _ in _pick_relevant_projects(profile, terms):
        project_bullets.extend([f"- {bullet}" for bullet in _pick_best_bullets(item.bullets or [], terms, limit=2)])

    summary = profile.summary or ("候选人职业资料整合摘要。" if is_zh else "Candidate with experience consolidated from multiple career materials.")
    jd_focus = ", ".join(jd_analysis.get("keywords", [])[:5]) or ("岗位要求" if is_zh else "the role requirements")
    skills_text = ", ".join(matched_skills) or ("待补充技能" if is_zh else "Skills to be refined")

    sections = [
        profile.name or ("候选人姓名" if is_zh else "Candidate Name"),
        profile.headline or ("定制化简历草稿" if is_zh else "Targeted CV Draft"),
        "",
        "职业概述" if is_zh else "Professional Summary",
        f"{summary} 该版本重点贴合 {jd_focus}。" if is_zh else f"{summary} This draft has been tailored toward {jd_focus}.",
        "",
        "核心技能" if is_zh else "Relevant Skills",
        skills_text,
        "",
        "经历亮点" if is_zh else "Experience Highlights",
        "\n".join(experience_bullets) or ("- 在此补充经历亮点。" if is_zh else "- Add experience highlights here."),
        "",
        "项目经历" if is_zh else "Selected Projects",
        "\n".join(project_bullets) or ("- 在此补充项目成果。" if is_zh else "- Add project achievements here."),
        "",
    ]

    return "\n".join(sections).strip() + "\n"


def generate_cv_draft_with_ai(
    profile: BaseProfile,
    jd_analysis: Dict[str, Union[str, List[str]]],
    jd_text: str,
    language: str = "en",
) -> str:
    focused_profile = _build_focused_profile(profile, jd_analysis, jd_text)
    profile_json = json.dumps(focused_profile, ensure_ascii=False, indent=2)
    output_language = "Chinese" if language == "zh" else "English"
    text = complete_text(
        f"You write concise targeted CV drafts in {output_language}. Use only evidence supported by the provided focused profile. Do not invent employers, dates, or achievements. Select only the most relevant evidence for the target role. Do not include every project or every bullet.",
        f"Create a one-page tailored CV draft in {output_language} plain text with sections for name, headline, professional summary, relevant skills, experience highlights, selected projects, and education if available. Avoid JSON, avoid mentioning file names, and do not show JD analysis.\n\nFocused candidate profile:\n{profile_json}\n\nJD analysis for internal use only:\n{jd_analysis}\n\nOriginal JD:\n{jd_text[:12000]}",
    )
    return (text.strip() + "\n") if text else generate_cv_draft(profile, jd_analysis, language)
