import os
import shutil
import uuid
from collections import Counter
from typing import Dict, List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response

from services.ai_client import DEFAULT_MODEL, complete_text, get_provider_name, is_openai_configured
from services.cv_generator import generate_cv_draft, generate_cv_draft_with_ai
from services.document_export import build_base_profile_docx, build_text_docx
from services.file_parser import extract_text
from services.jd_parser import analyze_jd, analyze_jd_with_ai
from services.language_utils import detect_text_language, language_label, normalize_target_language
from services.profile_formatter import parse_base_profile_text, render_base_profile_text
from services.profile_builder import build_base_profile_from_text, build_base_profile_with_ai

app = FastAPI(title="Personalized CV MVP")

UPLOAD_DIR = "uploads"
MAX_FILES = 5
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
BASE_LANGS = ("zh", "en")

os.makedirs(UPLOAD_DIR, exist_ok=True)

SESSION: Dict[str, object] = {
    "files": [],
    "base_notes": "",
    "tailor_notes": "",
    "quick_source_text": "",
    "base_profile": None,
    "base_profiles": {"zh": None, "en": None},
    "base_profile_language": "auto",
    "jd_text": "",
    "jd_analysis": None,
    "cv_draft": "",
    "mode": "build",
    "target_language": "auto",
    "use_ai": True,
}


def _ai_active() -> bool:
    return bool(SESSION.get("use_ai", True)) and is_openai_configured()


def _model_to_dict(model):
    if model is None:
        return None
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _detect_notes_language() -> str:
    return detect_text_language(str(SESSION["base_notes"]))


def _detect_tailor_notes_language() -> str:
    return detect_text_language(str(SESSION["tailor_notes"]))


def _stored_base_profiles() -> Dict[str, object]:
    profiles = SESSION.get("base_profiles")
    if isinstance(profiles, dict):
        return profiles
    SESSION["base_profiles"] = {"zh": None, "en": None}
    return SESSION["base_profiles"]


def _dominant_file_language() -> str:
    codes = [item["language"] for item in SESSION["files"] if item.get("language") in {"zh", "en", "mixed"}]
    if not codes:
        return "unknown"
    return Counter(codes).most_common(1)[0][0]


def _resolve_target_language(requested: str | None = None) -> str:
    requested = normalize_target_language(requested or str(SESSION.get("target_language") or "auto"))
    if requested != "auto":
        return requested

    notes_language = _detect_notes_language()
    file_language = _dominant_file_language()

    if notes_language in {"zh", "en", "mixed"}:
        return notes_language
    if file_language in {"zh", "en", "mixed"}:
        return file_language
    return "en"


def _base_output_languages(requested: str | None = None) -> List[str]:
    requested = normalize_target_language(requested or str(SESSION.get("target_language") or "auto"))
    if requested in {"zh", "en"}:
        return [requested]
    if requested == "mixed":
        return ["zh", "en"]

    file_codes = {item.get("language") for item in SESSION["files"] if item.get("language") in {"zh", "en", "mixed"}}
    notes_language = _detect_notes_language()

    if "mixed" in file_codes or notes_language == "mixed" or ({"zh", "en"} <= file_codes):
        return ["zh", "en"]

    resolved = _resolve_target_language(requested)
    return [resolved if resolved in {"zh", "en"} else "en"]


def _combine_session_text(target_language: str | None = None, include_notes: bool = True) -> str:
    resolved_language = _resolve_target_language(target_language)
    parts = []
    for item in SESSION["files"]:
        item_language = item.get("language", "unknown")
        if resolved_language != "mixed" and item_language not in {resolved_language, "mixed"}:
            continue
        parts.append(f"=== Source Material ({language_label(item_language)}) ===\n{item['text']}")

    if include_notes and str(SESSION["base_notes"]).strip():
        notes_language = _detect_notes_language()
        if resolved_language == "mixed" or notes_language in {resolved_language, "mixed", "unknown"}:
            parts.append(f"=== User Notes ({language_label(notes_language)}) ===\n{SESSION['base_notes']}")

    return "\n\n".join(parts)


def _combine_quick_tailor_text(target_language: str | None = None) -> str:
    resolved_language = _resolve_target_language(target_language)
    parts = []

    quick_source_text = str(SESSION["quick_source_text"]).strip()
    if quick_source_text:
        source_language = detect_text_language(quick_source_text)
        if resolved_language == "mixed" or source_language in {resolved_language, "mixed", "unknown"}:
            parts.append(f"=== Primary Resume Source ({language_label(source_language)}) ===\n{quick_source_text}")

    for item in SESSION["files"]:
        item_language = item.get("language", "unknown")
        if resolved_language != "mixed" and item_language not in {resolved_language, "mixed"}:
            continue
        parts.append(f"=== Supporting Material ({language_label(item_language)}) ===\n{item['text']}")

    tailor_notes = str(SESSION["tailor_notes"]).strip()
    if tailor_notes:
        notes_language = _detect_tailor_notes_language()
        if resolved_language == "mixed" or notes_language in {resolved_language, "mixed", "unknown"}:
            parts.append(f"=== Tailoring Notes ({language_label(notes_language)}) ===\n{tailor_notes}")

    return "\n\n".join(parts)


def _primary_base_language() -> str:
    for code in _base_output_languages(SESSION.get("target_language")):
        if _stored_base_profiles().get(code) is not None:
            return code
    for code in BASE_LANGS:
        if _stored_base_profiles().get(code) is not None:
            return code
    return "en"


def _refresh_primary_base_profile() -> None:
    primary = _primary_base_language()
    SESSION["base_profile_language"] = primary
    SESSION["base_profile"] = _stored_base_profiles().get(primary)


def _generate_profile_for_language(combined_text: str, language: str):
    return build_base_profile_with_ai(combined_text, language) if _ai_active() else build_base_profile_from_text(combined_text, language)


def _profile_quality_warnings(profile) -> List[str]:
    warnings: List[str] = []
    if profile is None:
        return warnings
    if not (profile.contact.email or profile.contact.phone or profile.contact.linkedin):
        warnings.append("联系方式未完整识别")
    if not profile.education:
        warnings.append("教育背景未完整识别")
    if not profile.skills:
        warnings.append("核心技能未完整识别")
    if not any(item.bullets for item in profile.experience):
        warnings.append("经历亮点细节偏少")
    return warnings


@app.get("/", response_class=HTMLResponse)
def read_index():
    with open("index.html", "r", encoding="utf-8") as handle:
        return handle.read()


@app.get("/session")
def get_session():
    profiles = _stored_base_profiles()
    _refresh_primary_base_profile()
    return {
        "files": [
            {
                "id": item["id"],
                "name": item["name"],
                "type": item["type"],
                "language": item.get("language", "unknown"),
                "language_label": language_label(item.get("language", "unknown")),
                "text_preview": item["text"][:200],
            }
            for item in SESSION["files"]
        ],
        "base_notes": SESSION["base_notes"],
        "tailor_notes": SESSION["tailor_notes"],
        "quick_source_text": SESSION["quick_source_text"],
        "notes_language": _detect_notes_language(),
        "tailor_notes_language": _detect_tailor_notes_language(),
        "file_count": len(SESSION["files"]),
        "max_files": MAX_FILES,
        "base_profile": _model_to_dict(SESSION["base_profile"]),
        "base_profile_text": render_base_profile_text(SESSION["base_profile"]) if SESSION["base_profile"] else "",
        "base_profile_text_zh": render_base_profile_text(profiles["zh"]) if profiles.get("zh") else "",
        "base_profile_text_en": render_base_profile_text(profiles["en"]) if profiles.get("en") else "",
        "base_profile_language": SESSION["base_profile_language"],
        "base_profile_languages": [code for code in BASE_LANGS if profiles.get(code) is not None],
        "jd_text": SESSION["jd_text"],
        "jd_analysis": SESSION["jd_analysis"],
        "cv_draft": SESSION["cv_draft"],
        "mode": SESSION["mode"],
        "target_language": SESSION["target_language"],
        "resolved_target_language": _resolve_target_language(),
        "ai_enabled": _ai_active(),
        "ai_available": is_openai_configured(),
        "use_ai": bool(SESSION.get("use_ai", True)),
        "openai_model": DEFAULT_MODEL,
        "ai_provider": get_provider_name(),
    }


@app.get("/health/ai")
def health_ai():
    if not is_openai_configured():
        return {"success": False, "message": "AI provider is not configured."}

    try:
        text = complete_text("Reply with OK only.", "Ping", temperature=0)
        return {
            "success": True,
            "provider": get_provider_name(),
            "model": DEFAULT_MODEL,
            "response": (text or "").strip(),
        }
    except Exception as exc:
        return {
            "success": False,
            "provider": get_provider_name(),
            "model": DEFAULT_MODEL,
            "message": str(exc),
        }


@app.post("/set-mode")
def set_mode(mode: str = Form("build"), target_language: str = Form("auto")):
    SESSION["mode"] = mode if mode in {"build", "quick"} else "build"
    SESSION["target_language"] = normalize_target_language(target_language)
    return {
        "success": True,
        "mode": SESSION["mode"],
        "target_language": SESSION["target_language"],
        "resolved_target_language": _resolve_target_language(),
    }


@app.post("/set-ai-enabled")
def set_ai_enabled(use_ai: str = Form("true")):
    enabled = str(use_ai).lower() in {"true", "1", "yes", "on"}
    SESSION["use_ai"] = enabled
    return {
        "success": True,
        "use_ai": enabled,
        "ai_enabled": _ai_active(),
        "ai_available": is_openai_configured(),
        "message": "AI generation enabled for this session." if enabled else "Switched to local mode for this session.",
    }


@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    current_count = len(SESSION["files"])
    if current_count + len(files) > MAX_FILES:
        return {"success": False, "message": f"You can keep up to {MAX_FILES} files in the current session."}

    added_files = []
    errors = []

    for file in files:
        original_name = file.filename or "uploaded_file"
        _, ext = os.path.splitext(original_name)
        ext = ext.lower()

        if ext not in ALLOWED_EXTENSIONS:
            errors.append(f"{original_name}: unsupported file type.")
            continue

        file_id = str(uuid.uuid4())
        save_path = os.path.join(UPLOAD_DIR, f"{file_id}{ext}")

        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        try:
            text = extract_text(save_path, ext)
        except Exception as exc:
            errors.append(f"{original_name}: parse failed ({exc}).")
            if os.path.exists(save_path):
                os.remove(save_path)
            continue

        detected_language = detect_text_language(text)
        SESSION["files"].append(
            {
                "id": file_id,
                "name": original_name,
                "path": save_path,
                "text": text,
                "type": ext.replace(".", "").upper(),
                "language": detected_language,
            }
        )
        added_files.append(f"{original_name} [{language_label(detected_language)}]")

    return {
        "success": True,
        "message": "Files uploaded.",
        "added_files": added_files,
        "errors": errors,
        "file_count": len(SESSION["files"]),
    }


@app.post("/save-base-notes")
def save_base_notes(notes: str = Form("")):
    SESSION["base_notes"] = notes
    return {
        "success": True,
        "message": "Base notes saved.",
        "notes_length": len(notes),
        "notes_language": _detect_notes_language(),
    }


@app.post("/save-tailor-input")
def save_tailor_input(source_text: str = Form(""), notes: str = Form("")):
    SESSION["quick_source_text"] = source_text
    SESSION["tailor_notes"] = notes
    return {
        "success": True,
        "message": "Tailor inputs saved.",
        "source_language": detect_text_language(source_text),
        "notes_language": _detect_tailor_notes_language(),
    }


@app.post("/use-base-profile-for-tailor")
def use_base_profile_for_tailor():
    profiles = _stored_base_profiles()
    preferred = _resolve_target_language(SESSION.get("target_language"))
    if preferred == "mixed":
        preferred = _primary_base_language()
    chosen = profiles.get(preferred) or profiles.get("zh") or profiles.get("en")
    if chosen is None:
        return {"success": False, "message": "Generate a base profile first."}

    SESSION["quick_source_text"] = render_base_profile_text(chosen)
    return {
        "success": True,
        "message": "Current base profile copied into Tailor source.",
        "quick_source_text": SESSION["quick_source_text"],
    }


@app.post("/remove-file/{file_id}")
def remove_file(file_id: str):
    for item in list(SESSION["files"]):
        if item["id"] == file_id:
            if os.path.exists(item["path"]):
                os.remove(item["path"])
            SESSION["files"].remove(item)
            return {"success": True, "message": f"Removed {item['name']}."}
    raise HTTPException(status_code=404, detail="File not found.")


@app.post("/clear-session")
def clear_session():
    for item in SESSION["files"]:
        if os.path.exists(item["path"]):
            os.remove(item["path"])

    SESSION["files"] = []
    SESSION["base_notes"] = ""
    SESSION["tailor_notes"] = ""
    SESSION["quick_source_text"] = ""
    SESSION["base_profile"] = None
    SESSION["base_profiles"] = {"zh": None, "en": None}
    SESSION["base_profile_language"] = "auto"
    SESSION["jd_text"] = ""
    SESSION["jd_analysis"] = None
    SESSION["cv_draft"] = ""
    SESSION["mode"] = "build"
    SESSION["target_language"] = "auto"
    return {"success": True, "message": "Session cleared."}


@app.post("/generate-base-profile")
def generate_base_profile(target_language: str = Form("auto")):
    SESSION["mode"] = "build"
    SESSION["target_language"] = normalize_target_language(target_language)
    output_languages = _base_output_languages(target_language)
    generated = {}

    for language in output_languages:
        combined_text = _combine_session_text(language)
        if not combined_text.strip():
            continue
        try:
            generated[language] = _generate_profile_for_language(combined_text, language)
        except Exception as exc:
            return {"success": False, "message": f"Base profile generation failed: {exc}"}

    if not generated:
        return {"success": False, "message": "No matching materials found for the selected language."}

    profiles = _stored_base_profiles()
    for language, profile in generated.items():
        profiles[language] = profile

    _refresh_primary_base_profile()
    primary_profile = SESSION["base_profile"]
    return {
        "success": True,
        "message": f"Base profile generated for {', '.join(language_label(code) for code in generated.keys())}.",
        "base_profile": _model_to_dict(primary_profile),
        "base_profile_text": render_base_profile_text(primary_profile) if primary_profile else "",
        "base_profile_text_zh": render_base_profile_text(profiles["zh"]) if profiles.get("zh") else "",
        "base_profile_text_en": render_base_profile_text(profiles["en"]) if profiles.get("en") else "",
        "base_profile_language": SESSION["base_profile_language"],
        "base_profile_languages": list(generated.keys()),
        "warnings": _profile_quality_warnings(primary_profile),
        "ai_enabled": _ai_active(),
    }


@app.post("/save-base-profile")
def save_base_profile(profile_text: str = Form(...), profile_language: str = Form("en")):
    if profile_language not in {"zh", "en"}:
        return {"success": False, "message": "Unsupported profile language."}

    fallback = _stored_base_profiles().get(profile_language)
    try:
        profile = parse_base_profile_text(profile_text, fallback)
    except Exception as exc:
        return {"success": False, "message": f"Base profile parse failed: {exc}"}

    _stored_base_profiles()[profile_language] = profile
    _refresh_primary_base_profile()
    return {
        "success": True,
        "message": f"Base profile saved for {language_label(profile_language)}.",
        "base_profile": _model_to_dict(profile),
        "base_profile_text": render_base_profile_text(profile),
        "base_profile_language": profile_language,
    }


@app.post("/analyze-jd")
def analyze_job_description(jd_text: str = Form(...), target_language: str = Form("auto")):
    if not jd_text.strip():
        return {"success": False, "message": "Please paste a job description first."}

    SESSION["target_language"] = normalize_target_language(target_language)
    try:
        analysis = analyze_jd_with_ai(jd_text) if _ai_active() else analyze_jd(jd_text)
    except Exception as exc:
        return {"success": False, "message": f"JD analysis failed: {exc}"}
    SESSION["jd_text"] = jd_text
    SESSION["jd_analysis"] = analysis
    return {
        "success": True,
        "message": "JD analyzed.",
        "jd_analysis": analysis,
        "ai_enabled": _ai_active(),
        "resolved_target_language": _resolve_target_language(target_language),
    }


@app.post("/generate-cv")
def generate_cv(mode: str = Form("build"), target_language: str = Form("auto")):
    SESSION["mode"] = mode if mode in {"build", "quick"} else "build"
    SESSION["target_language"] = normalize_target_language(target_language)
    resolved_language = _resolve_target_language(target_language)

    if not SESSION["jd_text"].strip():
        return {"success": False, "message": "Please paste a job description first."}

    if SESSION["jd_analysis"] is None:
        try:
            SESSION["jd_analysis"] = analyze_jd_with_ai(SESSION["jd_text"]) if _ai_active() else analyze_jd(SESSION["jd_text"])
        except Exception as exc:
            return {"success": False, "message": f"JD analysis failed: {exc}"}

    profiles = _stored_base_profiles()
    profile = profiles.get(resolved_language) or SESSION.get("base_profile")
    if SESSION["mode"] == "quick" or profile is None:
        combined_text = _combine_quick_tailor_text(resolved_language) if SESSION["mode"] == "quick" else _combine_session_text(resolved_language)
        if not combined_text.strip():
            return {"success": False, "message": "No matching materials found for the selected language."}
        try:
            profile = _generate_profile_for_language(combined_text, resolved_language)
        except Exception as exc:
            return {"success": False, "message": f"Base profile generation failed: {exc}"}
        if SESSION["mode"] != "quick":
            profiles[resolved_language] = profile
            _refresh_primary_base_profile()

    try:
        cv_draft = (
            generate_cv_draft_with_ai(profile, SESSION["jd_analysis"], SESSION["jd_text"], resolved_language)
            if _ai_active()
            else generate_cv_draft(profile, SESSION["jd_analysis"], resolved_language)
        )
    except Exception as exc:
        return {"success": False, "message": f"CV generation failed: {exc}"}
    SESSION["cv_draft"] = cv_draft
    return {
        "success": True,
        "message": f"CV draft generated in {language_label(resolved_language)} mode.",
        "cv_draft": cv_draft,
        "ai_enabled": _ai_active(),
        "resolved_target_language": resolved_language,
    }


@app.get("/export/base-profile")
def export_base_profile(language: str | None = None):
    profiles = _stored_base_profiles()
    language = language if language in {"zh", "en"} else _primary_base_language()
    profile = profiles.get(language)
    if profile is None:
        raise HTTPException(status_code=404, detail="Base profile not found.")

    text = render_base_profile_text(profile)
    return Response(
        content=text,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="base_profile_{language}.txt"'},
    )


@app.get("/export/base-profile-docx")
def export_base_profile_docx(language: str | None = None):
    profiles = _stored_base_profiles()
    language = language if language in {"zh", "en"} else _primary_base_language()
    profile = profiles.get(language)
    if profile is None:
        raise HTTPException(status_code=404, detail="Base profile not found.")

    return Response(
        content=build_base_profile_docx(profile),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="base_profile_{language}.docx"'},
    )


@app.get("/export/cv")
def export_cv():
    if not SESSION["cv_draft"]:
        raise HTTPException(status_code=404, detail="CV draft not found.")

    return Response(
        content=SESSION["cv_draft"],
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="tailored_cv.txt"'},
    )


@app.get("/export/cv-docx")
def export_cv_docx():
    if not SESSION["cv_draft"]:
        raise HTTPException(status_code=404, detail="CV draft not found.")

    return Response(
        content=build_text_docx("Tailored CV", SESSION["cv_draft"]),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="tailored_cv.docx"'},
    )
