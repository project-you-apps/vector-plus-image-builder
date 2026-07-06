"""Docling wrapper: run_ocr(file_bytes, filename, options) -> OcrResponse.

Uses Docling's DocumentConverter with EasyOCR + TableFormer + formula recognition
+ graphic region extraction. First call downloads models (~1-3 min on typical
connection); subsequent calls start instantly.

Serialized single-request-at-a-time via a module-level lock (queue is Day 2+).
"""
from __future__ import annotations

import base64
import io
import logging
import os
import threading
import time
from pathlib import PurePath
from typing import Optional

from PIL import Image

_log = logging.getLogger(__name__)

# Docling imports are deferred to first-call time. Import surface is large and
# some sub-imports trigger urllib3 which needs truststore already injected.
_DOCLING_READY = False
_CONVERTER: Optional[object] = None
_INIT_LOCK = threading.Lock()
_REQUEST_LOCK = threading.Lock()

# If a raw graphic PNG exceeds this, downsample to MAX_GRAPHIC_LONG_SIDE_PX on the long side.
_GRAPHIC_SIZE_BUDGET_BYTES = 500 * 1024
_MAX_GRAPHIC_LONG_SIDE_PX = 1024

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".webp", ".bmp", ".heic"}
_PDF_EXTS = {".pdf"}


def _ensure_docling() -> object:
    """Build the DocumentConverter once, on the first request.

    Kept lazy because Docling drags torch + transformers behind it — importing
    at module load would balloon startup time and eat memory before the exe
    ever handles a request.
    """
    global _CONVERTER, _DOCLING_READY
    if _DOCLING_READY and _CONVERTER is not None:
        return _CONVERTER

    with _INIT_LOCK:
        if _DOCLING_READY and _CONVERTER is not None:
            return _CONVERTER

        from docling.datamodel.base_models import InputFormat  # noqa: WPS433
        from docling.datamodel.pipeline_options import (  # noqa: WPS433
            EasyOcrOptions,
            PdfPipelineOptions,
        )
        from docling.document_converter import (  # noqa: WPS433
            DocumentConverter,
            ImageFormatOption,
            PdfFormatOption,
        )

        # Congraphic PDF + image pipeline: EasyOCR (EN), tables, optional formulas,
        # picture-image extraction so we can crop graphics for the response.
        #
        # Formula enrichment (LaTeX via CodeFormulaV2 VLM) is per-spec but eats
        # ~30 sec per formula-region on CPU — a 10-page paper turns into 10+ min.
        # Default OFF for CPU-only environments; opt in via env var when GPU is
        # available. Spec-compliant behavior is still one env var away.
        formulas_on = os.environ.get("VECTOR_PLUS_ENABLE_FORMULA_VLM", "").lower() in (
            "1", "true", "yes", "on",
        )
        # Andy 2026-07-05 PM (Grant's pitch deck): force_full_page_ocr rasterizes
        # every page and OCRs from the image, ignoring whatever text metadata the
        # PDF ships with. This is critical for PDFs whose ToUnicode font maps are
        # broken — Docling by default trusts the metadata and emits raw glyph IDs
        # (`/gid00053`) when the map fails, which is unreadable. The Cart Builder
        # classify_pdf gate routes such PDFs to Image Builder precisely so we can
        # apply this stronger extraction. Cost: OCR runs on clean-text pages too,
        # trading a modest speed penalty for extraction guarantee.
        ocr_opts = EasyOcrOptions(lang=["en"], force_full_page_ocr=True)
        pipeline_opts = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=True,
            do_formula_enrichment=formulas_on,
            ocr_options=ocr_opts,
            images_scale=1.0,
            generate_picture_images=True,
            generate_page_images=True,
        )

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_opts),
            }
        )

        _CONVERTER = converter
        _DOCLING_READY = True
        _log.info(
            "docling converter initialised (easyocr=en, tables=on, formulas=%s)",
            "on" if formulas_on else "off",
        )
        return converter


def _classify_source(filename: str) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext in _PDF_EXTS:
        return "pdf"
    if ext in _IMAGE_EXTS:
        return "image"
    # Fall back to "image" for unknown extensions Docling might still parse.
    return "image"


def _pil_to_base64_png(img: Image.Image) -> str:
    """Encode PIL image as base64 PNG. Downsamples if payload would be large."""
    if img.mode not in ("RGB", "RGBA", "L"):
        img = img.convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    payload = buf.getvalue()

    if len(payload) > _GRAPHIC_SIZE_BUDGET_BYTES:
        long_side = max(img.size)
        if long_side > _MAX_GRAPHIC_LONG_SIDE_PX:
            scale = _MAX_GRAPHIC_LONG_SIDE_PX / long_side
            new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
            img = img.resize(new_size, Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            payload = buf.getvalue()

    return base64.b64encode(payload).decode("ascii")


def _first_page_no(prov_list) -> int:
    if not prov_list:
        return 1
    try:
        return int(prov_list[0].page_no)
    except (AttributeError, ValueError, TypeError):
        return 1


def _bbox_tuple(prov_list) -> list:
    if not prov_list:
        return []
    try:
        bbox = prov_list[0].bbox
        return [float(bbox.l), float(bbox.t), float(bbox.r), float(bbox.b)]
    except (AttributeError, ValueError, TypeError):
        return []


def run_ocr(
    file_bytes: bytes,
    filename: str,
    *,
    include_graphics: bool = True,
    include_tables: bool = True,
    max_pages: int = 100,
) -> dict:
    """Run Docling OCR on an in-memory file. Returns a dict matching OcrResponse.

    Raises:
      ValueError — unsupported / corrupt file, or page-count over max_pages.
    """
    from docling_core.types.io import DocumentStream  # noqa: WPS433

    source_type = _classify_source(filename)
    started = time.time()

    with _REQUEST_LOCK:
        converter = _ensure_docling()
        stream = DocumentStream(name=filename, stream=io.BytesIO(file_bytes))

        try:
            result = converter.convert(stream, raises_on_error=True, max_num_pages=max_pages)
        except Exception as e:  # docling raises its own hierarchy; unify here
            raise ValueError(f"docling failed to parse {filename}: {e}") from e

        doc = result.document
        markdown = doc.export_to_markdown() if doc is not None else ""

        graphics: list[dict] = []
        tables: list[dict] = []

        # Andy 2026-07-05 PM: always include the original image as the first
        # graphic for image-source uploads. Docling's picture detector is
        # unpredictable (may extract 0 sub-graphics for a receipt photo,
        # multiple for a chart image, none for a text-only PNG). Users expect
        # the file they uploaded to be viewable in the cart regardless. This
        # also rescues cases where Docling extracts nothing at all (empty
        # markdown + empty graphics + empty tables), which would otherwise
        # drop the file from the cart entirely.
        if source_type == "image" and include_graphics:
            try:
                pil_original = Image.open(io.BytesIO(file_bytes))
                original_b64 = _pil_to_base64_png(pil_original)
                graphics.append({
                    "page": 1,
                    "caption": "Original source image",
                    "bbox": [],
                    "image_b64": original_b64,
                })
            except Exception as e:
                _log.warning("failed to encode original image %s: %s", filename, e)

        if doc is not None:
            if include_graphics:
                for pic in getattr(doc, "pictures", []) or []:
                    try:
                        caption = pic.caption_text(doc) or ""
                    except Exception:  # captions optional; don't fail the request
                        caption = ""
                    page = _first_page_no(getattr(pic, "prov", None))
                    bbox = _bbox_tuple(getattr(pic, "prov", None))
                    image_b64 = ""
                    try:
                        pil = pic.get_image(doc)
                        if pil is not None:
                            image_b64 = _pil_to_base64_png(pil)
                    except Exception as e:
                        _log.warning("graphic image extraction failed: %s", e)
                    graphics.append({
                        "page": page,
                        "caption": caption,
                        "bbox": bbox,
                        "image_b64": image_b64,
                    })

            if include_tables:
                for tab in getattr(doc, "tables", []) or []:
                    try:
                        html = tab.export_to_html(doc=doc)
                    except Exception:
                        html = ""
                    page = _first_page_no(getattr(tab, "prov", None))
                    bbox = _bbox_tuple(getattr(tab, "prov", None))
                    tables.append({
                        "page": page,
                        "html": html,
                        "bbox": bbox,
                    })

        page_count = 0
        if doc is not None:
            pages = getattr(doc, "pages", None) or {}
            try:
                page_count = len(pages)
            except TypeError:
                page_count = 0
        if page_count == 0 and source_type == "image":
            page_count = 1

        elapsed = time.time() - started

        return {
            "markdown": markdown or "",
            "graphics": graphics,
            "tables": tables,
            "source_type": source_type,
            "page_count": page_count,
            "elapsed_sec": round(elapsed, 3),
        }
