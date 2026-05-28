import re


UNIT_PATTERN = re.compile(
    r"(Unit\s*\d+[^\n]*|UNIT\s*\d+[^\n]*|Module\s*\d+[^\n]*|Chapter\s*\d+[^\n]*)",
    re.IGNORECASE,
)
MODULE_TITLE_PATTERN = re.compile(r"^\s*Module\s*:\s*(.+)$", re.IGNORECASE)
TOC_LINE_PATTERN = re.compile(
    r"^\s*((?:Unit|Module|Chapter)\s*\d+[A-Za-z]?[^\n]*?)(?:\s+\.{2,}\s*|\s+)(\d{1,3})\s*$",
    re.IGNORECASE,
)
PAGE_TYPE_KEYWORDS = {
    "cover_page": ["primary", "secondary", "book", "semester", "student's book"],
    "toc": ["contents", "table of contents"],
    "unit_divider": ["unit ", "module ", "chapter "],
    "grammar_page": ["grammar", "language focus", "sentence pattern"],
    "vocabulary_page": ["vocabulary", "word bank", "lexis"],
    "exercise_page": ["activity", "exercise", "answer the questions", "worksheet"],
}


def chunk_document(text: str) -> list[dict]:
    """Split textbook text into unit-level chunks with titles."""
    parts = re.split(UNIT_PATTERN, text)
    chunks: list[dict] = []
    current_title: str | None = None

    for part in parts:
        part = part.strip()
        if not part:
            continue

        if UNIT_PATTERN.match(part):
            current_title = part
            continue

        if current_title:
            chunks.append({"unit_title": current_title, "content": part})

    if not chunks and text.strip():
        chunks.append({"unit_title": "Document", "content": text.strip()})

    return chunks


def detect_toc_units(pages: list[str], max_pages: int = 8) -> list[str]:
    """Extract unit titles from likely TOC pages in the front matter."""
    titles: list[str] = []
    for page in pages[:max_pages]:
        lower = page.lower()
        if "contents" not in lower and "table of contents" not in lower:
            continue
        for line in page.splitlines():
            line = line.strip()
            if not line:
                continue
            if TOC_LINE_PATTERN.match(line):
                titles.append(re.sub(r"\s+\d{1,3}$", "", line).strip())
    return titles


def classify_page_type(page_text: str) -> str:
    text = (page_text or "").lower()
    if not text.strip():
        return "unknown"
    scored: dict[str, int] = {}
    for page_type, keywords in PAGE_TYPE_KEYWORDS.items():
        score = sum(1 for k in keywords if k in text)
        if score > 0:
            scored[page_type] = score
    if not scored:
        return "content_page"
    return max(scored.items(), key=lambda kv: kv[1])[0]


def detect_toc_map(pages: list[str], max_pages: int = 14) -> list[dict]:
    """Extract TOC unit map: unit title + printed start page."""
    toc_map: list[dict] = []
    for page_idx, page in enumerate(pages[:max_pages], start=1):
        if classify_page_type(page) != "toc":
            continue
        for line in page.splitlines():
            line = line.strip()
            if not line:
                continue
            m = TOC_LINE_PATTERN.match(line)
            if not m:
                continue
            title = m.group(1).strip()
            start_page = int(m.group(2))
            toc_map.append(
                {
                    "unit_title": title,
                    "start_page_label": start_page,
                    "toc_page_number": page_idx,
                    "evidence": line,
                }
            )
    return toc_map


def build_unit_hierarchy(pages: list[str], toc_map: list[dict]) -> list[dict]:
    """
    Build unit hierarchy using TOC first, then heading fallback.
    Returns units with page ranges and aggregated text.
    """
    if not pages:
        return []

    # Heuristic mapping from printed book pages to physical PDF pages.
    # We align using first TOC unit heading appearance.
    offset = 0
    if toc_map:
        first = toc_map[0]
        title = first["unit_title"].lower()
        for idx, page in enumerate(pages, start=1):
            if title in page.lower():
                offset = idx - first["start_page_label"]
                break

    segments: list[dict] = []
    if toc_map:
        sorted_map = sorted(toc_map, key=lambda x: x["start_page_label"])
        for i, item in enumerate(sorted_map):
            start = max(1, item["start_page_label"] + offset)
            if i + 1 < len(sorted_map):
                end = max(start, sorted_map[i + 1]["start_page_label"] + offset - 1)
            else:
                end = len(pages)
            seg_text = "\n\n".join(pages[start - 1 : end]).strip()
            if seg_text:
                segments.append(
                    {
                        "unit_title": item["unit_title"],
                        "start_page": start,
                        "end_page": end,
                        "content": seg_text,
                        "boundary_source": "toc",
                    }
                )
    if segments:
        return segments

    module_chunks = chunk_pages_by_module(pages)
    if len(module_chunks) >= 2:
        return module_chunks

    return chunk_pages_by_unit(pages)


def chunk_pages_by_unit(pages: list[str], toc_titles: list[str] | None = None) -> list[dict]:
    """Segment pages into units using heading starts, with TOC hints when available."""
    chunks: list[dict] = []
    current_title = ""
    current_start = 1
    buffer: list[str] = []
    toc_titles = toc_titles or []
    toc_lookup = {title.lower(): title for title in toc_titles}

    for page_idx, page in enumerate(pages, start=1):
        heading = None
        for line in page.splitlines()[:12]:
            line = line.strip()
            if UNIT_PATTERN.match(line):
                heading = line
                break
            if line.lower() in toc_lookup:
                heading = toc_lookup[line.lower()]
                break

        if heading:
            if buffer:
                chunks.append(
                    {
                        "unit_title": current_title or f"Segment {len(chunks) + 1}",
                        "content": "\n\n".join(buffer).strip(),
                        "start_page": current_start,
                        "end_page": page_idx - 1,
                    }
                )
                buffer = []
            current_title = heading
            current_start = page_idx

        buffer.append(page)

    if buffer:
        chunks.append(
            {
                "unit_title": current_title or "Document",
                "content": "\n\n".join(buffer).strip(),
                "start_page": current_start,
                "end_page": len(pages),
            }
        )

    return [chunk for chunk in chunks if chunk.get("content")]


def chunk_pages_by_module(pages: list[str]) -> list[dict]:
    """Segment full textbooks by pages that start with 'Module: ...'."""
    chunks: list[dict] = []
    current_title = ""
    current_start = 1
    buffer: list[str] = []

    for page_idx, page in enumerate(pages, start=1):
        heading = None
        for line in page.splitlines()[:20]:
            m = MODULE_TITLE_PATTERN.match(line.strip())
            if m:
                heading = f"Module: {m.group(1).strip()}"
                break

        if heading:
            if buffer:
                chunks.append(
                    {
                        "unit_title": current_title or f"Segment {len(chunks) + 1}",
                        "content": "\n\n".join(buffer).strip(),
                        "start_page": current_start,
                        "end_page": page_idx - 1,
                        "boundary_source": "module_heading",
                    }
                )
                buffer = []
            current_title = heading
            current_start = page_idx
        buffer.append(page)

    if buffer:
        chunks.append(
            {
                "unit_title": current_title or "Document",
                "content": "\n\n".join(buffer).strip(),
                "start_page": current_start,
                "end_page": len(pages),
                "boundary_source": "module_heading" if current_title else "fallback_document",
            }
        )

    return [chunk for chunk in chunks if chunk.get("content")]
