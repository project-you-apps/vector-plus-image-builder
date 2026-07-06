"""Pydantic response types for POST /ocr."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class GraphicItem(BaseModel):
    page: int = Field(description="1-indexed page number (1 for standalone images)")
    caption: str = Field(default="", description="Detected caption text, or empty")
    bbox: List[float] = Field(
        default_factory=list,
        description="[x0, y0, x1, y1] in page pixels; empty if unavailable",
    )
    image_b64: str = Field(
        default="",
        description="Base64-encoded PNG bytes of the graphic region; empty if extraction failed",
    )


class TableItem(BaseModel):
    page: int = Field(description="1-indexed page number")
    html: str = Field(default="", description="HTML-encoded table")
    bbox: List[float] = Field(
        default_factory=list,
        description="[x0, y0, x1, y1] in page pixels; empty if unavailable",
    )


class OcrResponse(BaseModel):
    markdown: str
    graphics: List[GraphicItem] = Field(default_factory=list)
    tables: List[TableItem] = Field(default_factory=list)
    source_type: str = Field(description="pdf | image")
    page_count: int
    elapsed_sec: float


class OcrError(BaseModel):
    error: str
    detail: Optional[str] = None
