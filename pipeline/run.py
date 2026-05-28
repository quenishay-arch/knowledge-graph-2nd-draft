"""
Phase 4: Run curriculum extraction across P1–S6 PDFs and export knowledge graph.
"""

import argparse
import json
import sys
from pathlib import Path
import re

if __package__ is None or __package__ == "":
    # Enables running as: `python pipeline/run.py`
    # (adds project root to sys.path so `import pipeline...` works)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.chunking import (
    build_unit_hierarchy,
    classify_page_type,
    detect_toc_map,
    detect_toc_units,
)
from pipeline.config import (
    BY_GRADE_DIR,
    KNOWLEDGE_GRAPH_JSON,
    KNOWLEDGE_GRAPH_XLSX,
    OUTPUT_DIR,
    RAW_PDF_DIR,
    discover_pdfs,
)
from pipeline.export import build_knowledge_graph, export_to_excel, export_to_json
from pipeline.extract import (
    classify_document_type,
    extract_entities,
    extract_unit_number,
    extract_global_metadata,
    get_llm_client,
    parse_filename_hints,
    resolve_grade,
)
from pipeline.ingest import ingest_document_pages_structured
from pipeline.models import DocumentAnalysis, LevelEvidence


CURRICULUM_LEVEL_HINTS = {
    "P1": {"greeting", "alphabet", "phonics", "five senses", "family", "cvc"},
    "P2": {"fun and games", "play safe", "consonant blends", "short sentences", "recipes"},
    "P3": {"digraph", "long vowel", "personal letter", "community", "paragraph"},
    "P4": {"environment", "festival", "healthy living", "comparative", "book report"},
    "P5": {"science and technology", "citizenship", "news article", "interview", "persuasive"},
    "P6": {"global issues", "fact and opinion", "implied meaning", "multi-paragraph"},
    "S1": {
        "bridging",
        "diary",
        "information report",
        "subject-verb agreement",
        "teenage life",
        "discussion forum",
        "comparative and superlative",
        "conditional sentences",
    },
    "S2": {"poem", "feature article", "past continuous", "inferencing"},
    "S3": {"argumentative", "formal letter", "persuasive speech", "register"},
    "S4": {"proposal", "hkdse", "rhetorical", "pop culture"},
    "S5": {"social issues", "sba", "writer's intention", "letter to the editor"},
    "S6": {"timed mock", "language arts", "critical study", "stylistic"},
}

GRADE_BANDS = {
    "lower_primary": {"P1", "P2", "P3"},
    "upper_primary": {"P4", "P5", "P6"},
    "junior_secondary": {"S1", "S2", "S3"},
    "senior_secondary": {"S4", "S5", "S6"},
}


def _unit_number_from_title(title: str) -> str:
    m = re.search(r"\b(?:Unit|U)\s*([0-9]{1,2})\b", title or "", re.IGNORECASE)
    return m.group(1) if m else ""


def _front_matter_text(pages: list[str]) -> str:
    snippets = pages[:5]
    for page in pages[:8]:
        lower = page.lower()
        if "contents" in lower or "table of contents" in lower:
            snippets.append(page)
    return "\n\n".join(snippets)[:20000]


def _infer_school_level(front_matter: str, source_code: str) -> tuple[str, list[str]]:
    text = (front_matter or "").lower()
    evidence: list[str] = []
    primary_hits = 0
    secondary_hits = 0

    primary_terms = ["primary", "phonics", "my family", "five senses", "cvc"]
    secondary_terms = [
        "secondary",
        "teenage",
        "argumentative",
        "discussion forum",
        "shop reviews",
        "hkdse",
    ]
    for t in primary_terms:
        if t in text:
            primary_hits += 1
            evidence.append(f"front matter term: {t}")
    for t in secondary_terms:
        if t in text:
            secondary_hits += 1
            evidence.append(f"front matter term: {t}")

    if source_code.upper().startswith("NTP"):
        secondary_hits += 1
        evidence.append(f"source code pattern suggests secondary: {source_code}")

    if secondary_hits > primary_hits:
        return "secondary", evidence
    if primary_hits > secondary_hits:
        return "primary", evidence
    return "unknown", evidence


def _infer_level_from_content(extractions: list[dict]) -> tuple[str, float, list[LevelEvidence]]:
    scores = {grade: 0.0 for grade in CURRICULUM_LEVEL_HINTS}
    evidence: list[LevelEvidence] = []
    for item in extractions:
        signals = (
            item.get("grammar_points", [])
            + item.get("vocabulary_themes", [])
            + item.get("language_skills", [])
            + [item.get("unit_title", "")]
        )
        for signal in signals:
            text = str(signal).lower()
            for grade, hints in CURRICULUM_LEVEL_HINTS.items():
                for hint in hints:
                    if hint in text:
                        # Weighted evidence: structural terms and complex text types get higher weight.
                        weight = 1.0
                        if any(k in hint for k in ["hkdse", "argumentative", "conditional", "rhetorical"]):
                            weight = 1.8
                        elif any(k in hint for k in ["discussion forum", "comparative", "interview", "inferencing"]):
                            weight = 1.3
                        scores[grade] += weight
                        evidence.append(
                            LevelEvidence(
                                evidence=str(signal),
                                suggested_level=grade,
                                confidence=min(1.0, 0.55 + (weight * 0.2)),
                            )
                        )

    # Band-first stabilization.
    band_scores = {band: 0.0 for band in GRADE_BANDS}
    for band, levels in GRADE_BANDS.items():
        band_scores[band] = sum(scores[level] for level in levels)
    best_band, best_band_score = max(band_scores.items(), key=lambda kv: kv[1])
    candidate_levels = GRADE_BANDS[best_band] if best_band_score > 0 else set(scores.keys())
    best = max(((g, s) for g, s in scores.items() if g in candidate_levels), key=lambda kv: kv[1])
    total = sum(scores.values()) or 1.0
    if best[1] <= 0:
        # Never return Unknown by default; pick by school band fallback later in caller.
        return "P3", 0.2, evidence
    return best[0], min(1.0, best[1] / total + 0.25), evidence


def _consistency_checks(extractions: list[dict], inferred_level: str) -> list[str]:
    issues: list[str] = []
    if not extractions:
        issues.append("No unit-level extractions were produced.")
        return issues
    if any(not x.get("unit_title") for x in extractions):
        issues.append("Some segments are missing unit titles.")

    hinted_levels = []
    for item in extractions:
        text = " ".join(
            item.get("grammar_points", [])
            + item.get("vocabulary_themes", [])
            + item.get("language_skills", [])
            + [item.get("unit_title", "")]
        ).lower()
        for level, hints in CURRICULUM_LEVEL_HINTS.items():
            if any(h in text for h in hints):
                hinted_levels.append(level)
                break
    if hinted_levels:
        unique = sorted(set(hinted_levels))
        if len(unique) >= 3:
            issues.append(
                f"Cross-unit level spread is wide ({', '.join(unique)}), check segmentation."
            )
        if inferred_level != "Unknown" and inferred_level not in unique:
            issues.append("Inferred level does not align with cross-unit grammar signals.")
    return issues


def process_document(
    client,
    pdf_path: Path,
    *,
    max_chunks: int | None = None,
) -> dict:
    print(f"\n=== Processing: {pdf_path.name} ===")
    page_records = ingest_document_pages_structured(pdf_path)
    pages = [p["text"] for p in page_records]
    page_types = [
        {"page_number": p["page_number"], "page_type": classify_page_type(p["text"])}
        for p in page_records
    ]
    front_matter = _front_matter_text(pages)
    filename_hints = parse_filename_hints(pdf_path)
    doc_type = classify_document_type(client, front_matter)
    metadata = extract_global_metadata(client, front_matter)
    school_level_trace: list[str] = []
    if not metadata.source_code and filename_hints["source_code"]:
        metadata.source_code = filename_hints["source_code"]
        metadata.evidence.append(f"source code from filename: {filename_hints['source_code']}")
    if metadata.school_level == "unknown":
        inferred_school_level, school_level_trace = _infer_school_level(front_matter, metadata.source_code)
        if inferred_school_level != "unknown":
            metadata.school_level = inferred_school_level
            metadata.evidence.extend(school_level_trace)
    metadata.filename_grade_hint = filename_hints["grade_token"]
    metadata.filename_unit_hint = filename_hints["unit_number"]
    if not metadata.unit_number:
        metadata.unit_number = extract_unit_number(front_matter) or filename_hints["unit_number"]
    resolved_grade, grade_evidence = resolve_grade(
        metadata.explicit_grade_label,
        metadata.school_level,
        filename_hints["grade_token"],
    )
    metadata.evidence.extend(grade_evidence)

    toc_titles = detect_toc_units(pages)
    toc_map = detect_toc_map(pages)
    chunks = build_unit_hierarchy(pages, toc_map=toc_map)
    if not chunks:
        # Final fallback for malformed PDFs.
        chunks = [{"unit_title": "Document", "start_page": 1, "end_page": len(pages), "content": "\n\n".join(pages)}]
    print(f"  Chunks: {len(chunks)}")

    if max_chunks is not None:
        chunks = chunks[:max_chunks]

    extractions = []
    for i, chunk in enumerate(chunks):
        print(f"  Extracting {i + 1}/{len(chunks)} …")
        try:
            ext = extract_entities(client, chunk)
            row = ext.model_dump()
            row["start_page"] = chunk.get("start_page")
            row["end_page"] = chunk.get("end_page")
            row["unit_number"] = _unit_number_from_title(row.get("unit_title", ""))
            extractions.append(row)
        except Exception as e:
            print(f"  Warning chunk {i + 1}: {e}")
            extractions.append(
                {
                    "unit_title": chunk.get("unit_title", ""),
                    "grammar_points": [],
                    "vocabulary_themes": [],
                    "language_skills": [],
                    "start_page": chunk.get("start_page"),
                    "end_page": chunk.get("end_page"),
                    "_error": str(e),
                }
            )

    decision_trace = list(grade_evidence)
    claimed_level = resolved_grade
    inferred_level = resolved_grade
    level_confidence = 0.95 if resolved_grade != "Unknown" else 0.0
    level_evidence = []
    if inferred_level == "Unknown":
        inferred_level, level_confidence, level_evidence = _infer_level_from_content(extractions)
        decision_trace.append(f"content evidence inferred level: {inferred_level}")

    if inferred_level == "Unknown":
        # Band fallback if extraction is minimal.
        inferred_level = "S1" if metadata.school_level == "secondary" else "P3"
        level_confidence = max(level_confidence, 0.2)
        decision_trace.append(f"band fallback applied from school_level={metadata.school_level}: {inferred_level}")
    consistency_issues = _consistency_checks(extractions, inferred_level)

    if claimed_level != "Unknown" and level_evidence:
        contradictory = [e for e in level_evidence if e.suggested_level != claimed_level]
        if contradictory:
            level_confidence = max(0.0, level_confidence - 0.25)
            decision_trace.append(
                f"claimed level {claimed_level} conflicts with {len(contradictory)} content signals"
            )

    if consistency_issues:
        level_confidence = max(0.0, level_confidence - 0.2)
        decision_trace.extend(consistency_issues)

    analysis = DocumentAnalysis(
        document_type=doc_type,
        metadata=metadata,
        claimed_level=claimed_level,
        inferred_level=inferred_level,
        level_confidence=level_confidence,
        level_evidence=level_evidence,
        consistency_issues=consistency_issues,
        level_decision_trace=decision_trace,
        total_units_detected=len(chunks),
        document_unit_number=metadata.unit_number or filename_hints["unit_number"],
    )

    return {
        "grade": inferred_level,
        "source_file": pdf_path.name,
        "document_unit_number": analysis.document_unit_number,
        "total_units_detected": analysis.total_units_detected,
        "toc_unit_count": len(toc_map),
        "page_types": page_types,
        "unit_hierarchy": [
            {
                "unit_title": c.get("unit_title", ""),
                "start_page": c.get("start_page"),
                "end_page": c.get("end_page"),
                "boundary_source": c.get("boundary_source", "heading"),
            }
            for c in chunks
        ],
        "document_analysis": analysis.model_dump(),
        "extractions": extractions,
    }


def run_pipeline(
    *,
    max_chunks: int | None = None,
    grades: list[str] | None = None,
) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BY_GRADE_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = discover_pdfs()

    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs found in {RAW_PDF_DIR}. "
            "Place p1.pdf … p6.pdf in data/raw_pdfs/"
        )

    client = get_llm_client()
    documents = []

    for path in pdfs:
        doc = process_document(client, path, max_chunks=max_chunks)
        if grades and doc["grade"] not in set(grades):
            continue
        documents.append(doc)
        safe_grade = re.sub(r"[^A-Za-z0-9_-]+", "_", doc["grade"]) or "Unknown"
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(doc["source_file"]).stem)
        grade_path = BY_GRADE_DIR / f"{safe_grade}_{stem}.json"
        with grade_path.open("w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
        print(f"  Saved {grade_path}")

    graph = build_knowledge_graph(documents)
    export_to_json(graph, KNOWLEDGE_GRAPH_JSON)
    export_to_excel(graph, KNOWLEDGE_GRAPH_XLSX)

    print(f"\nKnowledge graph JSON: {KNOWLEDGE_GRAPH_JSON}")
    print(f"Knowledge graph Excel: {KNOWLEDGE_GRAPH_XLSX}")
    return graph


def main():
    parser = argparse.ArgumentParser(description="P1–S6 curriculum knowledge graph export")
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Limit chunks per PDF (for testing)",
    )
    parser.add_argument(
        "--grades",
        nargs="*",
        help="Only run these grades (e.g. P1 P3)",
    )
    args = parser.parse_args()
    run_pipeline(max_chunks=args.max_chunks, grades=args.grades)


if __name__ == "__main__":
    main()
