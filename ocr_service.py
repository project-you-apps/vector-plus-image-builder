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

# --- Paper-wrapper preprocess tuning -----------------------------------------
# Rationale for these knobs is in _detect_document_bbox docstring.
# The Sysco demo-risk image sits at ~64% paper-frac; JFC (working case) sits
# at ~71%. The threshold is set between them so Sysco crops and JFC passes.
_PREPROCESS_LONG_SIDE_PX = 1200            # downsample working res for speed
_PREPROCESS_MIN_AREA_FRAC = 0.15           # candidate must cover >=15% of image
_PREPROCESS_SKIP_CROP_FRAC = 0.70          # if candidate already >=70% of image, skip
_PREPROCESS_ROW_BRIGHT_FRAC = 0.35         # per-row bright frac to keep during trim
_PREPROCESS_MARGIN_FRAC = 0.01             # 1% of short side kept as safety margin
_PREPROCESS_ENABLE_ENV = "VECTOR_PLUS_PAPER_WRAPPER_PREPROCESS"


def _detect_document_bbox(pil_img: "Image.Image") -> Optional[tuple]:
    """Locate a light document region against a dark background.

    Returns (x, y, w, h) in the ORIGINAL image's pixel coordinates, or None if
    no plausible candidate is found. Used by _preprocess_paper_wrapper to
    decide whether the frame is a phone-camera shot of a document on a
    countertop with a large dark border.

    Approach (fast, cv2-based, ~50-100 ms on typical camera photos):
      1. Downsample to _PREPROCESS_LONG_SIDE_PX for speed.
      2. Grayscale + gentle blur to knock out sensor noise.
      3. Otsu threshold splits the image into bright (paper + reflective
         countertop) and dark (shadowed countertop) classes.
      4. Morphological close bridges OCR-text gaps inside the paper so the
         paper becomes one connected component.
      5. Largest bright connected component's bbox is our first-pass region.
      6. Refinement: within that bbox, trim edge rows and columns whose bright
         fraction falls below _PREPROCESS_ROW_BRIGHT_FRAC. This removes
         reflective-countertop bleed that Otsu + close bridges in — brushed
         steel above/beside the paper has enough highlights to satisfy Otsu.

    Trade-offs:
      - Assumes paper is BRIGHTER than the surface it sits on. Fails on a
        white countertop (paper indistinguishable) — but that failure mode is
        also fine because there's no dark background to crop out.
      - Assumes a mostly-orthogonal camera angle. Doesn't do perspective
        correction — that's out of scope for this preprocessor.
    """
    try:
        import cv2  # noqa: WPS433 — cv2 is a Docling transitive dep
        import numpy as np  # noqa: WPS433
    except ImportError:
        _log.warning("cv2/numpy unavailable — paper-wrapper preprocess disabled")
        return None

    rgb = np.array(pil_img.convert("RGB"))
    h_orig, w_orig = rgb.shape[:2]

    long_side = max(h_orig, w_orig)
    if long_side > _PREPROCESS_LONG_SIDE_PX:
        scale = _PREPROCESS_LONG_SIDE_PX / long_side
        rgb_small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        rgb_small = rgb
    h_s, w_s = rgb_small.shape[:2]

    gray = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _thresh, binary = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num_labels, _labels, stats, _cent = cv2.connectedComponentsWithStats(
        closed, connectivity=8
    )
    if num_labels <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = int(np.argmax(areas)) + 1
    x, y, w, h, area = stats[largest_idx]
    if area / (h_s * w_s) < _PREPROCESS_MIN_AREA_FRAC:
        return None

    # Row/col density refinement — use the RAW binary (pre-close) to trim off
    # reflective-countertop bleed that the close op bridged in.
    sub = binary[y:y + h, x:x + w]
    if sub.size == 0:
        return None
    row_bright = sub.mean(axis=1) / 255.0
    col_bright = sub.mean(axis=0) / 255.0

    def _trim(vals) -> tuple:
        keep = vals >= _PREPROCESS_ROW_BRIGHT_FRAC
        if not keep.any():
            return 0, len(vals)
        idxs = np.where(keep)[0]
        return int(idxs[0]), int(idxs[-1] + 1)

    y0, y1 = _trim(row_bright)
    x0, x1 = _trim(col_bright)
    new_x = x + x0
    new_y = y + y0
    new_w = x1 - x0
    new_h = y1 - y0

    inv = 1.0 / scale
    return (
        int(round(new_x * inv)),
        int(round(new_y * inv)),
        int(round(new_w * inv)),
        int(round(new_h * inv)),
    )


def _preprocess_paper_wrapper(file_bytes: bytes, filename: str) -> tuple:
    """Detect paper-wrapper camera shots and crop the surrounding dark region.

    Returns (out_bytes, decision_str). If no crop applied, returns the
    original file_bytes unchanged. Never raises — any failure falls back to
    passthrough with a warning log.

    Only runs on image source-types (guarded by the caller). Preserves the
    original bytes for the "always include original source image" graphic
    that main.py appends downstream — the crop only affects what Docling
    receives.

    Decision log format (per task spec):
      [preprocess] {filename}: cropped from {orig_size} to {new_size}
      [preprocess] {filename}: no crop applied ({reason})
    """
    if os.environ.get(_PREPROCESS_ENABLE_ENV, "1").lower() in ("0", "false", "no", "off"):
        _log.info("[preprocess] %s: disabled by env", filename)
        return file_bytes, "disabled by env"

    try:
        pil = Image.open(io.BytesIO(file_bytes))
        # Materialise pixel data now — Image.open is lazy, and we're about to
        # look at the pixels twice (bbox detect + optional crop).
        pil.load()
    except Exception as e:
        _log.warning("[preprocess] %s: could not decode (%s) — passthrough", filename, e)
        return file_bytes, "decode failed"

    w_orig, h_orig = pil.size
    img_area = w_orig * h_orig
    if img_area <= 0:
        return file_bytes, "empty image"

    try:
        bbox = _detect_document_bbox(pil)
    except Exception as e:
        _log.warning("[preprocess] %s: bbox detection failed (%s) — passthrough", filename, e)
        return file_bytes, "bbox detect failed"

    if bbox is None:
        _log.info("[preprocess] %s: no crop applied (no candidate region)", filename)
        return file_bytes, "no candidate region"

    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        _log.info("[preprocess] %s: no crop applied (degenerate bbox)", filename)
        return file_bytes, "degenerate bbox"

    frac = (w * h) / img_area
    if frac >= _PREPROCESS_SKIP_CROP_FRAC:
        _log.info(
            "[preprocess] %s: no crop applied (document already fills frame at %.0f%%)",
            filename, frac * 100,
        )
        return file_bytes, f"document fills frame ({frac:.0%})"

    # Add a small safety margin so we don't shave paper edges.
    margin = int(round(min(w_orig, h_orig) * _PREPROCESS_MARGIN_FRAC))
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(w_orig, x + w + margin)
    y2 = min(h_orig, y + h + margin)

    try:
        cropped = pil.crop((x1, y1, x2, y2))
        # Re-encode as PNG so we don't depend on the source format's quirks.
        # Docling accepts a wide range of formats — PNG is lossless and
        # universally supported.
        buf = io.BytesIO()
        if cropped.mode not in ("RGB", "RGBA", "L"):
            cropped = cropped.convert("RGB")
        cropped.save(buf, format="PNG", optimize=False)
        out_bytes = buf.getvalue()
    except Exception as e:
        _log.warning("[preprocess] %s: crop/encode failed (%s) — passthrough", filename, e)
        return file_bytes, "crop/encode failed"

    _log.info(
        "[preprocess] %s: cropped from %dx%d to %dx%d (was %.0f%% of frame)",
        filename, w_orig, h_orig, cropped.size[0], cropped.size[1], frac * 100,
    )
    return out_bytes, f"cropped {w_orig}x{h_orig}->{cropped.size[0]}x{cropped.size[1]}"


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

        # Paper-wrapper preprocess: for phone-camera shots of an invoice on
        # a dark countertop (Sysco-style demo-risk case), crop the surrounding
        # dark region before handing to Docling. This is a NO-OP for
        # already-tight images, PDFs, and non-camera source-types. The
        # original file_bytes is still preserved for the "original source
        # image" graphic below.
        docling_bytes = file_bytes
        if source_type == "image":
            try:
                docling_bytes, _decision = _preprocess_paper_wrapper(file_bytes, filename)
            except Exception as e:
                _log.warning("[preprocess] %s: unexpected failure (%s) — passthrough", filename, e)
                docling_bytes = file_bytes

        stream = DocumentStream(name=filename, stream=io.BytesIO(docling_bytes))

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
