DOCUMENT_TYPE_PROMPT = """
You classify educational PDF snippets into a single document type.

Choose exactly one:
- full_textbook
- workbook
- single_unit
- worksheet
- assessment_paper
- toc_only
- unknown

Rules:
- Use only explicit evidence in the snippet.
- Include concise evidence strings copied or paraphrased from text.
- Do not infer grade or curriculum in this step.
"""

GLOBAL_METADATA_PROMPT = """
You extract global textbook metadata from cover pages, headers and table of contents.

Return ONLY explicit metadata:
- explicit_grade_label: labels like "Primary 3", "P3", "Book 3A"
- publisher
- textbook_series
- source_code: series code if shown (e.g., NTP3E)
- semester_or_book
- unit_number: if explicitly shown on cover/header (e.g., Unit 1, U1)
- school_level: primary | secondary | unknown
- units_explicitly_listed: true only if unit/module list is visible
- evidence: short snippets supporting each field

Important:
- Do NOT infer or guess missing values.
- If unknown, return empty string (or unknown for school_level).
"""

CURRICULUM_EXTRACTION_PROMPT = """
You extract curriculum structure from one unit of a Hong Kong English textbook.

Extract ONLY what appears in the text:
- unit_title: module/unit heading if present
- grammar_points: language structures, grammar focus (list of strings)
- vocabulary_themes: vocabulary topics or word groups (list of strings)
- vocabulary_words: actual vocabulary words when explicitly listed (list of strings)
- language_skills: Reading, Writing, Speaking, Listening, Phonics, etc.

Rules:
- No invention.
- Keep lists concise and deduplicated.
- If a field is missing, return an empty list (or empty string for unit_title).
"""
