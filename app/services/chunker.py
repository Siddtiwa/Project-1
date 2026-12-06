import logging
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""],
)

LIST_ITEM_PATTERN = re.compile(
    r"^\s*(?:"
    r"(?:\(?[a-zA-Z]\)|[a-zA-Z][.)])"
    r"|(?:\d+[.)])"
    r"|(?:\(?[ivxlcdmIVXLCDM]+\))"
    r"|[•▪◦‣]\s*"
    r")\s+"
)

ATTACHED_ELEMENT_TYPES = {
    "note",
    "warning",
    "caution",
    "important",
    "example",
}

# Only these labels are treated as actual section boundaries.
# Other elements classified as headings are retained as content.
SECTION_HEADING_PATTERN = re.compile(
    r"^(?:"
    r"PROFESSIONAL SUMMARY|SUMMARY|"
    r"PROFESSIONAL EXPERIENCE|WORK EXPERIENCE|EXPERIENCE|"
    r"EDUCATION|ACADEMIC BACKGROUND|"
    r"TECHNICAL SKILLS|SKILLS|"
    r"PROJECTS|CERTIFICATIONS|"
    r"ADDITIONAL STRENGTHS|"
    r"ACHIEVEMENTS|"
    r"PUBLICATIONS|"
    r"LANGUAGES"
    r")$",
    re.IGNORECASE,
)


def recursive_chunking(text: str) -> list[str]:
    """Split oversized text while preserving content."""
    return text_splitter.split_text(text)


def is_list_item(text: str) -> bool:
    return bool(LIST_ITEM_PATTERN.match(text))


def split_into_chunks(pages: list[dict]) -> list[dict]:
    """
    Create structure-aware chunks from parsed document pages.

    Preserve headings, list items, continuation lines and
    attached notes while respecting a soft chunk-size limit.
    """

    if not pages:
        raise ValueError("Cannot chunk an empty document.")

    chunks = []
    current_heading = None
    section_units = []

    def add_chunk(text, page_start, page_end, heading):
        text = text.strip()

        if not text:
            return

        chunks.append({
            "text": text,
            "page_start": page_start,
            "page_end": page_end,
            "heading": heading,
            "chunk_index": len(chunks),
        })

    def flush_section():
        nonlocal section_units

        if not section_units:
            return

        heading_prefix = (
            f"Section: {current_heading}\n\n"
            if current_heading
            else ""
        )

        current_units = []
        current_size = len(heading_prefix)
        current_page_start = None
        current_page_end = None

        def flush_current():
            nonlocal current_units
            nonlocal current_size
            nonlocal current_page_start
            nonlocal current_page_end

            if not current_units:
                return

            content = "\n\n".join(
                unit["text"] for unit in current_units
            )

            add_chunk(
                heading_prefix + content,
                current_page_start,
                current_page_end,
                current_heading,
            )

            current_units = []
            current_size = len(heading_prefix)
            current_page_start = None
            current_page_end = None

        for unit in section_units:
            unit_text = unit["text"]
            unit_size = len(unit_text) + 2

            available_size = max(
                1,
                CHUNK_SIZE - len(heading_prefix),
            )

            # Oversized logical units must still be split.
            if len(unit_text) > available_size:
                flush_current()

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=available_size,
                    chunk_overlap=min(
                        CHUNK_OVERLAP,
                        max(0, available_size - 1),
                    ),
                    length_function=len,
                    separators=["\n\n", "\n", ". ", " ", ""],
                )

                parts = splitter.split_text(unit_text)

                for part in parts:
                    add_chunk(
                        heading_prefix + part,
                        unit["page_start"],
                        unit["page_end"],
                        current_heading,
                    )

                continue

            # Start a new chunk only between logical units.
            if (
                current_units
                and current_size + unit_size > CHUNK_SIZE
            ):
                flush_current()

            if current_page_start is None:
                current_page_start = unit["page_start"]

            current_page_end = unit["page_end"]
            current_units.append(unit)
            current_size += unit_size

        flush_current()
        section_units = []

    def add_element(element: dict, page_number: int):
        nonlocal section_units

        text = element.get("text", "").strip()
        element_type = element.get("type", "paragraph")

        if not text:
            return

        # Notes and warnings stay with the preceding logical unit.
        if element_type in ATTACHED_ELEMENT_TYPES and section_units:
            previous = section_units[-1]
            previous["text"] += "\n\n" + text
            previous["page_end"] = page_number
            return

        # A new list item starts a new logical unit.
        if element_type == "list_item" or is_list_item(text):
            section_units.append({
                "text": text,
                "page_start": page_number,
                "page_end": page_number,
            })
            return

        # Continuation lines remain attached to the previous unit.
        if section_units:
            previous = section_units[-1]
            previous["text"] += " " + text
            previous["page_end"] = page_number
        else:
            section_units.append({
                "text": text,
                "page_start": page_number,
                "page_end": page_number,
            })

    for page in pages:
        page_number = page["page_number"]

        for element in page.get("elements", []):
            text = element.get("text", "").strip()

            if not text:
                continue

            is_section_heading = bool(
                SECTION_HEADING_PATTERN.fullmatch(text)
            )

            if is_section_heading:
                flush_section()
                current_heading = text

            else:
                # Includes content lines classified as headings,
                # such as degree names and university details.
                add_element(element, page_number)

    flush_section()

    if not chunks:
        raise ValueError("No chunks could be created.")

    logger.info(
        "Created %s structure-aware chunks.",
        len(chunks),
    )

    return chunks
