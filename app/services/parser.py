
from pathlib import Path
from collections import Counter
import logging
import re
import statistics

import pymupdf

logger = logging.getLogger(__name__)

REPEATED_LINE_THRESHOLD = 0.6
HEADER_REGION = 0.10
FOOTER_REGION = 0.90

# Heading detection thresholds
HEADING_SIZE_RATIO = 1.15
MIN_HEADING_SIZE = 11
MAX_HEADING_LENGTH = 180


def normalize_line(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    # Remove stray punctuation immediately before structural labels.
    text = re.sub(
        r"^[\s.:;,]+(?=(?:NOTE|WARNING|CAUTION|IMPORTANT|EXAMPLE)\b)",
        "",
        text,
        flags=re.IGNORECASE,
    )

    return text


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = text.replace("\u00a0", " ")
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_page_blocks(page) -> list[dict]:
    """
    Extract text blocks while preserving font information
    for heading detection.
    """
    page_dict = page.get_text("dict", sort=True)
    extracted = []

    for block in page_dict["blocks"]:
        if block.get("type") != 0:
            continue

        lines = []
        font_sizes = []
        is_bold = False

        for line in block.get("lines", []):
            line_text = ""
            line_sizes = []
            line_bold = False

            for span in line.get("spans", []):
                span_text = span.get("text", "")
                if not span_text:
                    continue

                line_text += span_text

                size = span.get("size", 0)
                if size:
                    line_sizes.append(size)
                    font_sizes.append(size)

                font_name = span.get("font", "").lower()
                flags = span.get("flags", 0)

                if "bold" in font_name or flags & 16:
                    line_bold = True

            line_text = normalize_line(line_text)

            if line_text:
                lines.append({
                    "text": line_text,
                    "font_size": (
                        max(line_sizes) if line_sizes else 0
                    ),
                    "is_bold": line_bold,
                })

            is_bold = is_bold or line_bold

        block_text = clean_text(
            "\n".join(line["text"] for line in lines)
        )

        if not block_text:
            continue

        extracted.append({
            "text": block_text,
            "lines": lines,
            "y0": block["bbox"][1],
            "y1": block["bbox"][3],
            "x0": block["bbox"][0],
            "x1": block["bbox"][2],
            "font_sizes": font_sizes,
            "is_bold": is_bold,
        })

    return extracted


def find_repeated_marginal_lines(
    pages: list[list[dict]],
) -> set[str]:
    if len(pages) < 3:
        return set()

    counts = Counter()

    for page_blocks in pages:
        page_lines = set()

        for block in page_blocks:
            for line in block["text"].splitlines():
                normalized = normalize_line(line)

                if normalized:
                    page_lines.add(normalized)

        counts.update(page_lines)

    threshold = max(
        3,
        int(len(pages) * REPEATED_LINE_THRESHOLD),
    )

    return {
        line
        for line, count in counts.items()
        if count >= threshold
    }


def remove_repeated_headers_footers(
    page_blocks: list[dict],
    page_height: float,
    repeated_lines: set[str],
) -> list[dict]:

    cleaned_blocks = []

    for block in page_blocks:
        y_position = (block["y0"] + block["y1"]) / 2

        is_margin = (
            y_position < page_height * HEADER_REGION
            or y_position > page_height * FOOTER_REGION
        )

        if not is_margin:
            cleaned_blocks.append(block)
            continue

        remaining_lines = [
            line
            for line in block["lines"]
            if normalize_line(line["text"]) not in repeated_lines
        ]

        if remaining_lines:
            updated_block = block.copy()
            updated_block["lines"] = remaining_lines
            updated_block["text"] = clean_text(
                "\n".join(
                    line["text"] for line in remaining_lines
                )
            )
            updated_block["font_sizes"] = [
                line["font_size"]
                for line in remaining_lines
                if line["font_size"]
            ]

            if updated_block["text"]:
                cleaned_blocks.append(updated_block)

    return cleaned_blocks


def extract_with_ocr(page) -> str:
    try:
        text_page = page.get_textpage_ocr(
            language="eng",
            dpi=200,
            full=True,
        )

        return clean_text(
            page.get_text(textpage=text_page)
        )

    except Exception:
        logger.exception(
            "OCR failed on page %s",
            page.number + 1,
        )
        return ""


def estimate_body_font_size(
    page_blocks: list[dict],
) -> float:
    font_sizes = [
        size
        for block in page_blocks
        for size in block["font_sizes"]
        if size > 0
    ]

    if not font_sizes:
        return 0

    return statistics.median(font_sizes)



def looks_like_heading(
    line: dict,
    body_font_size: float,
) -> bool:

    text = line["text"].strip()
    font_size = line["font_size"]
    is_bold = line["is_bold"]

    if not text or len(text) > MAX_HEADING_LENGTH:
        return False

    if re.fullmatch(r"[\d\s.]+", text):
        return False

    if text.endswith((".", "?", "!", ";", ",")):
        return False

    if body_font_size <= 0:
        return False

    if (
        font_size >= MIN_HEADING_SIZE
        and font_size >= body_font_size * HEADING_SIZE_RATIO
    ):
        return True

    if (
        is_bold
        and len(text) <= 90
        and len(text.split()) >= 2
        and font_size >= body_font_size * 0.95
    ):
        return True

    return False



# Generic structural markers found in many document types.
STRUCTURAL_MARKER_PATTERN = re.compile(
    r"(?i)(?<!\w)"
    r"(NOTE\s*\d*|WARNING|CAUTION|IMPORTANT|EXAMPLE)"
    r"\s*[:.]?\s*"
)

LIST_ITEM_PATTERN = re.compile(
    r"^\s*(?:"
    r"(?:\(?[a-zA-Z]\)|[a-zA-Z][.)])"
    r"|(?:\d+[.)])"
    r"|(?:\(?[ivxlcdmIVXLCDM]+\))"
    r"|[•▪◦‣]\s*"
    r")\s+"
)

CAPTION_PATTERN = re.compile(
    r"^(?:figure|table|chart|exhibit|diagram)\s+\d+\b",
    re.IGNORECASE,
)


def split_structural_markers(text: str) -> list[dict]:
    """Separate inline notes and warnings from surrounding text."""

    matches = list(STRUCTURAL_MARKER_PATTERN.finditer(text))

    if not matches:
        return [{"type": "paragraph", "text": text}]

    elements = []
    cursor = 0

    for match in matches:
        preceding_text = text[cursor:match.start()].strip()

        if preceding_text:
            elements.append({
                "type": "paragraph",
                "text": preceding_text,
            })

        marker = match.group(1).upper()
        marker_text = match.group(0).strip()
        content_start = match.end()

        next_match = next(
            (
                candidate
                for candidate in matches
                if candidate.start() >= content_start
            ),
            None,
        )

        content_end = (
            next_match.start()
            if next_match
            else len(text)
        )

        content = text[content_start:content_end].strip()

        # Keep the label attached to its explanatory text.
        elements.append({
            "type": marker.split()[0].lower(),
            "text": f"{marker_text} {content}".strip(),
        })

        cursor = content_end

    remaining = text[cursor:].strip()

    if remaining:
        elements.append({
            "type": "paragraph",
            "text": remaining,
        })

    return [
        element
        for element in elements
        if element["text"]
    ]


def classify_element(text: str) -> str:
    """Classify a text line using generic structural patterns."""

    if LIST_ITEM_PATTERN.match(text):
        return "list_item"

    if CAPTION_PATTERN.match(text):
        return "caption"

    return "paragraph"



def blocks_to_elements(
    page_blocks: list[dict],
) -> list[dict]:

    body_font_size = estimate_body_font_size(page_blocks)
    elements = []

    for block in page_blocks:
        for line in block["lines"]:
            text = normalize_line(line["text"])

            if not text:
                continue

            if looks_like_heading(line, body_font_size):
                elements.append({
                    "type": "heading",
                    "text": text,
                })
                continue

            split_elements = split_structural_markers(text)

            for element in split_elements:
                element_text = normalize_line(element["text"])

                if not element_text:
                    continue

                if element["type"] == "paragraph":
                    element["type"] = classify_element(element_text)

                element["text"] = element_text
                elements.append(element)

    return elements

def extract_page_elements(
    page,
    repeated_lines: set[str],
) -> list[dict]:

    blocks = extract_page_blocks(page)

    blocks = remove_repeated_headers_footers(
        blocks,
        page.rect.height,
        repeated_lines,
    )

    elements = blocks_to_elements(blocks)

    extracted_text = "\n".join(
        element["text"] for element in elements
    )

    if len(extracted_text.strip()) < 30:
        logger.info(
            "Using OCR on page %s",
            page.number + 1,
        )

        ocr_text = extract_with_ocr(page)

        if len(ocr_text) > len(extracted_text):
            elements = [
                {"type": "paragraph", "text": ocr_text}
            ]

    return elements


def parse_pdf(file_path: Path) -> list[dict]:
    pages = []

    with pymupdf.open(file_path) as document:

        all_page_blocks = [
            extract_page_blocks(page)
            for page in document
        ]

        repeated_lines = find_repeated_marginal_lines(
            all_page_blocks
        )

        for page_number, page in enumerate(
            document,
            start=1,
        ):
            elements = extract_page_elements(
                page,
                repeated_lines,
            )

            if elements:
                pages.append({
                    "page_number": page_number,
                    "elements": elements,
                })

    return pages


def parse_txt(file_path: Path) -> list[dict]:
    text = file_path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    )

    text = clean_text(text)

    if not text:
        raise ValueError(
            "No readable text found in document."
        )

    elements = []

    for block in re.split(r"\n\s*\n", text):
        block = block.strip()

        if not block:
            continue

        if block.startswith("#"):
            elements.append({
                "type": "heading",
                "text": block.lstrip("#").strip(),
            })
        else:
            elements.append({
                "type": "paragraph",
                "text": block,
            })

    return [{
        "page_number": 1,
        "elements": elements,
    }]


def parse_document(file_path: Path) -> list[dict]:
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        pages = parse_pdf(file_path)

    elif extension == ".txt":
        pages = parse_txt(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    if not pages:
        raise ValueError(
            "No readable text found in document."
        )

    return pages
