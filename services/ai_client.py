import json
import os
from typing import Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

def _load_local_env() -> None:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_path = os.path.join(project_root, ".env")
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_local_env()

AI_PROVIDER = os.getenv("AI_PROVIDER", "openai").lower()
DEFAULT_MODEL = os.getenv(
    "AI_MODEL",
    os.getenv("DEEPSEEK_MODEL", os.getenv("OPENAI_MODEL", "gpt-4.1")),
)


def _provider_api_key() -> str:
    if AI_PROVIDER == "deepseek":
        return os.getenv("DEEPSEEK_API_KEY", "")
    return os.getenv("OPENAI_API_KEY", "")


def is_openai_configured() -> bool:
    return bool(_provider_api_key()) and OpenAI is not None


def get_openai_client() -> Optional["OpenAI"]:
    if not is_openai_configured():
        return None
    if AI_PROVIDER == "deepseek":
        return OpenAI(api_key=_provider_api_key(), base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    return OpenAI(api_key=_provider_api_key())


def get_provider_name() -> str:
    return AI_PROVIDER


def complete_text(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> Optional[str]:
    client = get_openai_client()
    if client is None:
        return None
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        stream=False,
    )
    return response.choices[0].message.content or ""


def _extract_json_object(text: str) -> Optional[dict]:
    text = (text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return None
    return None


def complete_json(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> Optional[dict]:
    text = complete_text(
        system_prompt + " Return valid JSON only.",
        user_prompt,
        temperature=temperature,
    )
    payload = _extract_json_object(text or "")
    if payload is not None:
        return payload

    client = get_openai_client()
    if client is None or not text:
        return None

    try:
        repair = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Convert the provided content into a valid JSON object only. Do not add explanation.",
                },
                {
                    "role": "user",
                    "content": text[:16000],
                },
            ],
            temperature=0,
            stream=False,
        )
        repaired_text = repair.choices[0].message.content or ""
        return _extract_json_object(repaired_text)
    except Exception:
        return None
