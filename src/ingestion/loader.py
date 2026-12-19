from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader

from src.config import SUPPORTED_EXTENSIONS


# Dataclass of Document Page
@dataclass(frozen=True)
class LoadedPage:
    source: str
    page: int
    text: str
    total_pages: int

# Replcae whitespace and extra newlines with a single space or newline, respectively.
def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00","")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# We take the file object and filename as input and return a list of LoadedPage objects.
def load_document(file_obj: BinaryIO, filename: str) -> list[LoadedPage]:
    # check if the file extension is supported or not
    suffix = Path(filename).suffix.lower()
    # If the file extension is not supported, raise a ValueError with a message indicating the allowed types.
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValueError(f"Unsupported file type `{suffix or filename}. Allowed types are: {allowed}`")

    # Read the file content as bytes and check if it's empty. If it is, return an empty list.
    raw_bytes = file_obj.read()
    if not raw_bytes:
        return []

    # Take one Empty List to store Page Objects
    pages: list[LoadedPage] = []

    # If PDF than We will take the Data from the PDF Reader and Extract the Text from Each Page. If it's not a PDF, we will decode the bytes to a string and create a single LoadedPage object.
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        total_pages = len(reader.pages)
        for page_num, page in enumerate(reader.pages, start=1):
            cleaned = normalize_whitespace(page.extract_text() or "")
            if cleaned:
                pages.append(
                    LoadedPage(
                        source=filename,
                        page=page_num,
                        text=cleaned,
                        total_pages=total_pages,
                    )
                )
    else:
        cleaned = normalize_whitespace(raw_bytes.decode("utf-8", errors="replace"))
        if cleaned:
            pages.append(
                LoadedPage(
                    source=filename,
                    page=1,
                    text=cleaned,
                    total_pages=1,
                )
            )
    return pages