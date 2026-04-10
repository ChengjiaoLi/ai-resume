from io import BytesIO

from docx import Document

from models.schemas import BaseProfile
from services.profile_formatter import render_base_profile_text


def build_base_profile_docx(profile: BaseProfile) -> bytes:
    document = Document()
    document.add_heading(profile.name or "Base Profile", level=0)

    for block in render_base_profile_text(profile).split("\n\n"):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if len(lines) == 1:
            document.add_paragraph(lines[0])
            continue

        first_line = lines[0]
        body_lines = lines[1:]
        document.add_heading(first_line, level=1)
        for line in body_lines:
            if line.startswith("- "):
                document.add_paragraph(line[2:], style="List Bullet")
            else:
                document.add_paragraph(line)

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def build_text_docx(title: str, content: str) -> bytes:
    document = Document()
    document.add_heading(title, level=0)
    for line in content.splitlines():
        clean = line.strip()
        if not clean:
            document.add_paragraph("")
        elif clean.startswith("- "):
            document.add_paragraph(clean[2:], style="List Bullet")
        elif len(clean) < 40 and clean == line.strip():
            document.add_heading(clean, level=1)
        else:
            document.add_paragraph(clean)

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()
