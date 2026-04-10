import re
from typing import Dict, List

from models.schemas import BaseProfile, Contact, EducationItem, ExperienceItem, ProjectItem

SECTION_HEADERS = {
    "en": {
        "headline": "Headline",
        "summary": "Professional Summary",
        "contact": "Contact",
        "skills": "Core Skills",
        "languages": "Languages",
        "experience": "Experience Highlights",
        "projects": "Selected Projects",
        "education": "Education",
    },
    "zh": {
        "headline": "职业标题",
        "summary": "职业概述",
        "contact": "联系方式",
        "skills": "核心技能",
        "languages": "语言能力",
        "experience": "经历亮点",
        "projects": "项目经历",
        "education": "教育背景",
    },
}


def _contains_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def _detect_profile_language(profile: BaseProfile) -> str:
    sample = " ".join([
        profile.name or "",
        profile.headline or "",
        profile.summary or "",
        " ".join(profile.skills),
    ])
    return "zh" if _contains_chinese(sample) else "en"


def _headers(profile: BaseProfile) -> Dict[str, str]:
    return SECTION_HEADERS[_detect_profile_language(profile)]


def _join_non_empty(parts: List[str], sep: str = " | ") -> str:
    return sep.join([part for part in parts if part])


def render_base_profile_text(profile: BaseProfile) -> str:
    headers = _headers(profile)
    is_zh = _detect_profile_language(profile) == "zh"
    lines: List[str] = []
    lines.append(profile.name or ("候选人姓名" if is_zh else "Candidate Name"))
    lines.append("")

    if profile.headline:
        lines.append(headers["headline"])
        lines.append(profile.headline)
        lines.append("")

    if profile.summary:
        lines.append(headers["summary"])
        lines.append(profile.summary)
        lines.append("")

    lines.append(headers["contact"])
    lines.append(
        _join_non_empty(
            [
                profile.contact.email,
                profile.contact.phone,
                profile.contact.location,
                profile.contact.linkedin,
                profile.contact.github,
            ]
        )
        or ("请补充联系方式。" if is_zh else "Add contact details here.")
    )
    lines.append("")

    lines.append(headers["skills"])
    lines.append(", ".join(profile.skills) if profile.skills else ("请补充核心技能。" if is_zh else "Add key skills here."))
    lines.append("")

    lines.append(headers["languages"])
    lines.append(", ".join(profile.languages) if profile.languages else ("请补充语言能力。" if is_zh else "Add languages here."))
    lines.append("")

    lines.append(headers["experience"])
    if profile.experience:
        for item in profile.experience:
            title_line = _join_non_empty([item.title, item.company], " | ")
            if title_line:
                lines.append(title_line)
            if item.start_date or item.end_date:
                lines.append(_join_non_empty([item.start_date, item.end_date], " - "))
            for bullet in item.bullets:
                lines.append(f"- {bullet}")
            lines.append("")
    else:
        lines.append("请补充经历亮点。" if is_zh else "Add experience highlights here.")
        lines.append("")

    lines.append(headers["projects"])
    if profile.projects:
        for item in profile.projects:
            if item.name:
                lines.append(item.name)
            if item.context:
                lines.append(item.context)
            for bullet in item.bullets:
                lines.append(f"- {bullet}")
            lines.append("")
    else:
        lines.append("请补充项目经历。" if is_zh else "Add projects here.")
        lines.append("")

    lines.append(headers["education"])
    if profile.education:
        for item in profile.education:
            header = _join_non_empty([item.degree, item.institution], " | ")
            if header:
                lines.append(header)
            if item.start_date or item.end_date:
                lines.append(_join_non_empty([item.start_date, item.end_date], " - "))
            if item.details:
                lines.append(item.details)
            lines.append("")
    else:
        lines.append("请补充教育背景。" if is_zh else "Add education here.")

    return "\n".join(lines).strip() + "\n"


def parse_base_profile_text(text: str, fallback: BaseProfile | None = None) -> BaseProfile:
    fallback = fallback or BaseProfile()
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    if not blocks:
        return fallback

    profile = BaseProfile(**(fallback.model_dump() if hasattr(fallback, "model_dump") else fallback.dict()))
    profile.name = blocks[0].splitlines()[0].strip()
    header_values = {value for group in SECTION_HEADERS.values() for value in group.values()}
    section_map: Dict[str, List[str]] = {}
    current_header = None
    current_lines: List[str] = []

    for block in blocks[1:]:
        lines = [line.rstrip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        header = lines[0].strip()
        if header in header_values:
            if current_header is not None:
                section_map[current_header] = current_lines[:]
            current_header = header
            current_lines = lines[1:]
        elif current_header is not None:
            current_lines.extend(lines)

    if current_header is not None:
        section_map[current_header] = current_lines[:]

    def pick(*keys: str) -> List[str]:
        for key in keys:
            if key in section_map:
                return section_map[key]
        return []

    profile.headline = " ".join(pick("Headline", "职业标题")).strip()
    profile.summary = " ".join(pick("Professional Summary", "职业概述")).strip()

    contact_line = " ".join(pick("Contact", "联系方式")).strip()
    contact_parts = [part.strip() for part in contact_line.split("|")]
    profile.contact = Contact(
        email=contact_parts[0] if len(contact_parts) > 0 else "",
        phone=contact_parts[1] if len(contact_parts) > 1 else "",
        location=contact_parts[2] if len(contact_parts) > 2 else "",
        linkedin=contact_parts[3] if len(contact_parts) > 3 else "",
        github=contact_parts[4] if len(contact_parts) > 4 else "",
    )

    skills_line = " ".join(pick("Core Skills", "核心技能")).strip()
    profile.skills = [item.strip() for item in skills_line.split(",") if item.strip() and "Add" not in item and "请补充" not in item]

    languages_line = " ".join(pick("Languages", "语言能力")).strip()
    profile.languages = [item.strip() for item in languages_line.split(",") if item.strip() and "Add" not in item and "请补充" not in item]

    profile.experience = _parse_experience_blocks(pick("Experience Highlights", "经历亮点")) or profile.experience
    profile.projects = _parse_project_blocks(pick("Selected Projects", "项目经历")) or profile.projects
    profile.education = _parse_education_blocks(pick("Education", "教育背景")) or profile.education
    return profile


def _split_blocks(lines: List[str]) -> List[List[str]]:
    blocks: List[List[str]] = []
    current: List[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _parse_experience_blocks(lines: List[str]) -> List[ExperienceItem]:
    blocks = _split_blocks(lines)
    items: List[ExperienceItem] = []
    for block in blocks:
        header = block[0]
        title, company = _split_pair(header, "|")
        bullets = [line[2:].strip() for line in block if line.startswith("- ")]
        date_line = next((line for line in block[1:] if " - " in line and not line.startswith("- ")), "")
        start_date, end_date = _split_pair(date_line, " - ")
        items.append(ExperienceItem(title=title, company=company, start_date=start_date, end_date=end_date, bullets=bullets))
    return [item for item in items if item.title or item.company or item.bullets]


def _parse_project_blocks(lines: List[str]) -> List[ProjectItem]:
    blocks = _split_blocks(lines)
    items: List[ProjectItem] = []
    for block in blocks:
        name = block[0]
        context = ""
        bullets = []
        for line in block[1:]:
            if line.startswith("- "):
                bullets.append(line[2:].strip())
            elif not context:
                context = line
        items.append(ProjectItem(name=name, context=context, bullets=bullets))
    return [item for item in items if item.name or item.context or item.bullets]


def _parse_education_blocks(lines: List[str]) -> List[EducationItem]:
    blocks = _split_blocks(lines)
    items: List[EducationItem] = []
    for block in blocks:
        degree, institution = _split_pair(block[0], "|")
        date_line = block[1] if len(block) > 1 and " - " in block[1] else ""
        start_date, end_date = _split_pair(date_line, " - ")
        details = " ".join([line for line in block[1:] if line != date_line]).strip()
        items.append(EducationItem(degree=degree, institution=institution, start_date=start_date, end_date=end_date, details=details))
    return [item for item in items if item.degree or item.institution or item.details]


def _split_pair(value: str, separator: str) -> tuple[str, str]:
    if separator in value:
        left, right = value.split(separator, 1)
        return left.strip(), right.strip()
    return value.strip(), ""
