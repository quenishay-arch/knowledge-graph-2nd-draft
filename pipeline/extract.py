import os
import re
from pathlib import Path

import instructor
from openai import OpenAI

from pipeline.config import DEPLOYMENT
from pipeline.models import (
    CurriculumExtraction,
    DocumentTypeClassification,
    GlobalMetadata,
)
from pipeline.prompts import (
    CURRICULUM_EXTRACTION_PROMPT,
    DOCUMENT_TYPE_PROMPT,
    GLOBAL_METADATA_PROMPT,
)
from pipeline.validate import validate_schema


def _azure_v1_base_url(endpoint: str) -> str:
    endpoint = endpoint.strip().rstrip("/")
    if "/openai/deployments/" in endpoint:
        endpoint = endpoint.split("/openai/deployments/")[0].rstrip("/")
    if endpoint.endswith("/openai/v1"):
        return endpoint + "/"
    if endpoint.endswith("/openai"):
        return endpoint + "/v1/"
    return endpoint + "/openai/v1/"


def get_llm_client() -> instructor.Instructor:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    key = os.getenv("AZURE_OPENAI_API_KEY")
    if not endpoint or not key:
        raise ValueError(
            "Missing AZURE_OPENAI_ENDPOINT or AZURE_OPENAI_API_KEY"
        )
    return instructor.from_openai(
        OpenAI(api_key=key, base_url=_azure_v1_base_url(endpoint))
    )


def extract_entities(
    client: instructor.Instructor,
    chunk: dict,
    *,
    model: str | None = None,
) -> CurriculumExtraction:
    """Run LLM extraction on one chunk and return validated entities."""
    deployment = model or DEPLOYMENT
    user_content = chunk.get("content", "")
    if chunk.get("unit_title"):
        user_content = f"Unit: {chunk['unit_title']}\n\n{user_content}"

    response = client.chat.completions.create(
        model=deployment,
        response_model=CurriculumExtraction,
        messages=[
            {"role": "system", "content": CURRICULUM_EXTRACTION_PROMPT},
            {"role": "user", "content": user_content},
        ],
    )
    data = response.model_dump()
    if not data.get("unit_title") and chunk.get("unit_title"):
        data["unit_title"] = chunk["unit_title"]
    return validate_schema(data)


def classify_document_type(
    client: instructor.Instructor,
    text: str,
    *,
    model: str | None = None,
) -> DocumentTypeClassification:
    deployment = model or DEPLOYMENT
    return client.chat.completions.create(
        model=deployment,
        response_model=DocumentTypeClassification,
        messages=[
            {"role": "system", "content": DOCUMENT_TYPE_PROMPT},
            {"role": "user", "content": text[:12000]},
        ],
    )


def extract_global_metadata(
    client: instructor.Instructor,
    text: str,
    *,
    model: str | None = None,
) -> GlobalMetadata:
    deployment = model or DEPLOYMENT
    response = client.chat.completions.create(
        model=deployment,
        response_model=GlobalMetadata,
        messages=[
            {"role": "system", "content": GLOBAL_METADATA_PROMPT},
            {"role": "user", "content": text[:14000]},
        ],
    )
    return response


GRADE_LABEL_PATTERN = re.compile(
    r"\b(?:Primary|P|Secondary|S)\s*([1-6])\b|\bBook\s*([1-6])([A-B])?\b",
    re.IGNORECASE,
)
UNIT_LABEL_PATTERN = re.compile(r"\b(?:Unit|U)\s*([0-9]{1,2})\b", re.IGNORECASE)


def parse_filename_hints(pdf_path: str | Path) -> dict:
    name = Path(pdf_path).stem
    hints = {
        "source_code": "",
        "grade_token": "",
        "unit_number": "",
        "evidence": [],
    }

    code_match = re.match(r"^([A-Za-z]+[0-9][A-Za-z0-9]*)", name)
    if code_match:
        hints["source_code"] = code_match.group(1)
        hints["evidence"].append(f"filename source code: {hints['source_code']}")

    for token in re.split(r"[_\-.]+", name):
        m = re.search(r"\b([PS]?\d{1,2}[A-B]?)U(\d{1,2})\b", token, re.IGNORECASE)
        if m:
            hints["grade_token"] = m.group(1).upper()
            hints["unit_number"] = m.group(2)
            hints["evidence"].append(f"filename token: {m.group(0)}")
            break

    if not hints["unit_number"]:
        unit = re.search(r"\bU(\d{1,2})\b", name, re.IGNORECASE)
        if unit:
            hints["unit_number"] = unit.group(1)
            hints["evidence"].append(f"filename unit: U{hints['unit_number']}")
    return hints


def extract_unit_number(text: str) -> str:
    match = UNIT_LABEL_PATTERN.search(text or "")
    return match.group(1) if match else ""


def normalize_grade_label(label: str, school_level: str = "unknown") -> str:
    match = GRADE_LABEL_PATTERN.search(label or "")
    if not match:
        return "Unknown"
    num = match.group(1) or match.group(2)
    normalized = label.strip().lower()
    if "primary" in normalized or normalized.startswith("p"):
        prefix = "P"
    elif "secondary" in normalized or normalized.startswith("s"):
        prefix = "S"
    elif school_level == "secondary":
        prefix = "S"
    else:
        prefix = "P"
    return f"{prefix}{num}"


def resolve_grade(
    explicit_grade_label: str,
    school_level: str,
    filename_grade_token: str,
) -> tuple[str, list[str]]:
    evidence: list[str] = []
    explicit = normalize_grade_label(explicit_grade_label, school_level=school_level)
    if explicit != "Unknown":
        evidence.append(f"explicit grade label: {explicit_grade_label}")
        return explicit, evidence

    token = (filename_grade_token or "").strip().upper()
    if not token:
        return "Unknown", evidence

    if token.startswith("P") or token.startswith("S"):
        resolved = token[:2] if len(token) >= 2 else "Unknown"
        evidence.append(f"filename explicit grade token: {token}")
        return resolved, evidence

    evidence.append(f"filename token ignored as ambiguous: {token}")
    return "Unknown", evidence
