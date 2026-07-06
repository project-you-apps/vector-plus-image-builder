"""Smoke test for Vector+ Image Builder Day 1.

Run this in a SECOND terminal while `python main.py` is running.

Usage:
    python smoke_test.py                # auth + endpoint checks (fast; no model download)
    python smoke_test.py --build        # + run all 8 test files at
                                        #   docs/vps-internal/Test Images/ through POST /ocr
                                        #   (first run downloads models on first hit)
    python smoke_test.py --preprocess   # unit-level paper-wrapper preprocess checks
                                        #   (no server needed, no model download)
    python smoke_test.py --base URL     # override default http://127.0.0.1:7879
    python smoke_test.py --file PATH    # OCR a single arbitrary file and dump result
"""
from __future__ import annotations

import argparse
import io
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE = "http://127.0.0.1:7879"
TOKEN_PATH = Path.home() / ".vector-plus" / "token"

# 8 test files per the benchmark set. Sysco expected to fail (both benchmark tools failed).
TEST_IMAGES_DIR = Path(
    r"d:\Waving Cat Learning Systems\Persistent Session Memory\project-you"
    r"\docs\vps-internal\Test Images"
)

TEST_FILES = [
    "A BIOLOGICALLY PLAUSIBLE ASSOCIATIVE MEMORY.pdf",
    "Mind the Gap - Why Neural Memory Fails Under Semantic Density.pdf",
    "The Indra Representation Hypothesis.pdf",
    "jfc-matsunoki-mississippi-2026-06-03.jpg",
    "sysco-cafefremont-2026-06-17.jpg",
    "hierarchy.jpg",
    "Association Processor Path Map-MODERN NOTES.png",
    "first 8 in minesweeper.png",
]

# Expected-failure allowlist. Sysco was previously here because the phone-camera
# shot on a dark countertop confused Docling's layout classifier — but the
# paper-wrapper preprocess (2026-07-06) crops the dark border before Docling
# sees it, so Sysco now passes. Set kept empty as scaffolding for future known
# failures.
EXPECTED_FAILURE: set[str] = set()


def _http(method: str, url: str, *, token: str | None = None,
          json_body: dict | None = None,
          multipart: list[tuple[str, str, bytes, str]] | None = None,
          timeout: int = 30,
          ) -> tuple[int, dict | str]:
    headers: dict[str, str] = {}
    data: bytes | None = None

    if token:
        headers["Authorization"] = f"Bearer {token}"

    if json_body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(json_body).encode()
    elif multipart:
        boundary = "----smokeboundary" + str(int(time.time()))
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        parts: list[bytes] = []
        for field_name, filename, content, ctype in multipart:
            parts.append(f"--{boundary}\r\n".encode())
            if filename:
                parts.append(
                    f'Content-Disposition: form-data; name="{field_name}"; '
                    f'filename="{filename}"\r\nContent-Type: {ctype}\r\n\r\n'.encode()
                )
            else:
                parts.append(
                    f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'.encode()
                )
            parts.append(content if isinstance(content, bytes) else str(content).encode())
            parts.append(b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        data = b"".join(parts)

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            body_bytes = resp.read()
    except urllib.error.HTTPError as e:
        status = e.code
        body_bytes = e.read()

    try:
        body: dict | str = json.loads(body_bytes.decode())
    except (json.JSONDecodeError, UnicodeDecodeError):
        body = body_bytes.decode(errors="replace")
    return status, body


def _check(name: str, expected: int, actual: int, body: object) -> bool:
    ok = actual == expected
    marker = "PASS" if ok else "FAIL"
    print(f"  [{marker}] {name}: HTTP {actual}")
    if not ok:
        print(f"         body: {body}")
    return ok


def _mime_for(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    return mime or "application/octet-stream"


def _post_ocr(base: str, token: str, path: Path, *, timeout: int = 1800) -> tuple[int, dict | str, float]:
    started = time.time()
    with open(path, "rb") as f:
        data = f.read()
    status, body = _http(
        "POST", f"{base}/ocr", token=token,
        multipart=[("file", path.name, data, _mime_for(path))],
        timeout=timeout,
    )
    return status, body, time.time() - started


def _run_endpoint_checks(base: str, token: str) -> list[bool]:
    print("=== Auth + endpoint checks ===")
    passed: list[bool] = []

    status, body = _http("GET", f"{base}/health")
    passed.append(_check("GET /health (no auth)", 200, status, body))

    status, body = _http("GET", f"{base}/capabilities")
    passed.append(_check("GET /capabilities (no auth)", 200, status, body))
    if isinstance(body, dict) and "ocr" not in body.get("capabilities", []):
        print(f"         WARN: expected 'ocr' in capabilities, got {body.get('capabilities')}")

    status, body = _http("POST", f"{base}/pair", json_body={"token": "wrong-token"})
    passed.append(_check("POST /pair (bad token)", 401, status, body))

    status, body = _http("POST", f"{base}/pair", json_body={"token": token})
    passed.append(_check("POST /pair (real token)", 200, status, body))

    # Verify /ocr requires auth. Use a tiny valid PNG so the auth check fires
    # before Docling tries to parse a bogus payload.
    tiny_png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c63f8cfc0f01f0005000101f6f74ae90000000049454e44ae426082"
    )
    status, body = _http(
        "POST", f"{base}/ocr",
        multipart=[("file", "tiny.png", tiny_png, "image/png")],
    )
    passed.append(_check("POST /ocr (no auth)", 401, status, body))

    return passed


def _run_full_smoke(base: str, token: str) -> list[bool]:
    print()
    print(f"=== POST /ocr sweep across {len(TEST_FILES)} test files ===")
    if not TEST_IMAGES_DIR.exists():
        print(f"  ERROR: test images dir not found: {TEST_IMAGES_DIR}")
        return [False]

    passed: list[bool] = []
    for name in TEST_FILES:
        path = TEST_IMAGES_DIR / name
        if not path.exists():
            print(f"  [SKIP] {name}: file missing at {path}")
            passed.append(False)
            continue

        print(f"  -> {name} ({path.stat().st_size // 1024} KB) ...", flush=True)
        try:
            status, body, elapsed = _post_ocr(base, token, path)
        except Exception as e:
            print(f"     FAIL: {e}")
            passed.append(name in EXPECTED_FAILURE)
            continue

        if status != 200 or not isinstance(body, dict):
            expected_bad = name in EXPECTED_FAILURE
            tag = "EXPECTED-FAIL" if expected_bad else "FAIL"
            print(f"     [{tag}] HTTP {status} elapsed={elapsed:.1f}s body={str(body)[:200]}")
            passed.append(expected_bad)
            continue

        md_len = len(body.get("markdown", "") or "")
        graphics_ct = len(body.get("graphics") or [])
        tabs = len(body.get("tables") or [])
        pages = body.get("page_count")
        stype = body.get("source_type")
        server_elapsed = body.get("elapsed_sec")

        # "Usable output" heuristic: >100 chars of markdown OR any graphic/table.
        looks_good = md_len > 100 or graphics_ct > 0 or tabs > 0
        expected_bad = name in EXPECTED_FAILURE
        if looks_good:
            print(
                f"     [PASS] md={md_len} chars graphics={graphics_ct} tabs={tabs} pages={pages} "
                f"type={stype} elapsed={server_elapsed}s (wall={elapsed:.1f}s)"
            )
            passed.append(True)
        else:
            if expected_bad:
                print(f"     [EXPECTED-EMPTY] md={md_len} chars — Sysco fails on both benchmarks too")
                passed.append(True)
            else:
                print(f"     [FAIL] near-empty md={md_len} chars graphics={graphics_ct} tabs={tabs}")
                passed.append(False)

    return passed


def _run_preprocess_checks() -> list[bool]:
    """Unit-level tests of the paper-wrapper preprocessor.

    Runs without the FastAPI server or Docling models — imports ocr_service
    directly and calls _preprocess_paper_wrapper against fixture images.
    Verifies:
      - Sysco (paper on dark countertop, ~64% coverage) → CROPS
      - JFC (paper on dark countertop, ~71% coverage)  → NO CROP
      - Non-invoice image                              → NO CROP
      - Each decision returns in <200ms (perf budget)
      - Fallback safety: garbage bytes returned unchanged, no exception
    """
    print()
    print("=== paper-wrapper preprocess unit checks ===")
    passed: list[bool] = []

    # Late import so the endpoint-only smoke path doesn't need cv2/numpy.
    try:
        # Allow running from a different cwd — this file lives in image-builder/.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from ocr_service import _preprocess_paper_wrapper  # type: ignore
        from PIL import Image
    except Exception as e:
        print(f"  [FAIL] could not import ocr_service: {e}")
        return [False]

    def _check_decision(name: str, expect_crop: bool) -> bool:
        path = TEST_IMAGES_DIR / name
        if not path.exists():
            print(f"  [SKIP] {name}: missing at {path}")
            return False
        file_bytes = path.read_bytes()
        started = time.time()
        out_bytes, decision = _preprocess_paper_wrapper(file_bytes, name)
        elapsed_ms = (time.time() - started) * 1000

        cropped = out_bytes is not file_bytes and len(out_bytes) != len(file_bytes)
        # Also allow same-length passthrough when the sizes decode identically
        # (safer signal than byte identity).
        try:
            orig_size = Image.open(io.BytesIO(file_bytes)).size
            out_size = Image.open(io.BytesIO(out_bytes)).size
            cropped = orig_size != out_size
        except Exception:
            pass

        ok = cropped == expect_crop
        marker = "PASS" if ok else "FAIL"
        expect = "CROP" if expect_crop else "no-crop"
        actual = "CROP" if cropped else "no-crop"
        print(
            f"  [{marker}] {name}: expected {expect}, got {actual} "
            f"({elapsed_ms:.0f} ms, decision={decision!r})"
        )
        if elapsed_ms > 200:
            print(f"         WARN: perf budget 200ms exceeded ({elapsed_ms:.0f} ms)")
        return ok

    passed.append(_check_decision("sysco-cafefremont-2026-06-17.jpg", expect_crop=True))
    passed.append(_check_decision("jfc-matsunoki-mississippi-2026-06-03.jpg", expect_crop=False))
    passed.append(_check_decision("first 8 in minesweeper.png", expect_crop=False))

    # Corrupt-bytes safety: should return input unchanged, not raise.
    try:
        garbage = b"not an image at all, just some bytes"
        out_bytes, decision = _preprocess_paper_wrapper(garbage, "garbage.jpg")
        ok = out_bytes == garbage
        marker = "PASS" if ok else "FAIL"
        print(f"  [{marker}] garbage.jpg: input returned unchanged (decision={decision!r})")
        passed.append(ok)
    except Exception as e:
        print(f"  [FAIL] garbage.jpg raised {type(e).__name__}: {e}")
        passed.append(False)

    return passed


def _run_single(base: str, token: str, path: Path) -> int:
    print(f"POST /ocr {path} ({path.stat().st_size} bytes) ...")
    status, body, elapsed = _post_ocr(base, token, path)
    print(f"HTTP {status} wall={elapsed:.1f}s")
    if isinstance(body, dict):
        md = body.get("markdown", "") or ""
        print(f"markdown chars: {len(md)}")
        print(f"graphics: {len(body.get('graphics') or [])}")
        print(f"tables: {len(body.get('tables') or [])}")
        print(f"source_type: {body.get('source_type')}")
        print(f"page_count: {body.get('page_count')}")
        print(f"elapsed_sec: {body.get('elapsed_sec')}")
        print()
        print("--- markdown preview (first 400 chars) ---")
        print(md[:400])
    else:
        print(body)
    return 0 if status == 200 else 2


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true", help="run all 8 test files through /ocr")
    p.add_argument("--preprocess", action="store_true",
                   help="unit-level paper-wrapper preprocess checks (no server, no models)")
    p.add_argument("--base", default=DEFAULT_BASE, help=f"base URL (default {DEFAULT_BASE})")
    p.add_argument("--file", type=str, default=None, help="run a single arbitrary file")
    args = p.parse_args()

    # --preprocess is server-free: skip token load and endpoint checks.
    if args.preprocess and not (args.build or args.file):
        passed = _run_preprocess_checks()
        print()
        total = len(passed)
        won = sum(passed)
        if won == total:
            print(f"ALL PASSED ({won}/{total})")
            return 0
        print(f"FAILED: {total - won} of {total}")
        return 2

    if not TOKEN_PATH.exists():
        print(f"ERROR: Token file not found at {TOKEN_PATH}")
        print("Is main.py running? Start it in another terminal first.")
        return 1
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    print(f"Loaded token from {TOKEN_PATH}: {token[:8]}...")
    print(f"Target base URL: {args.base}")
    print()

    if args.file:
        return _run_single(args.base, token, Path(args.file))

    passed = _run_endpoint_checks(args.base, token)
    if args.preprocess:
        passed.extend(_run_preprocess_checks())
    if args.build:
        passed.extend(_run_full_smoke(args.base, token))

    print()
    total = len(passed)
    won = sum(passed)
    if won == total:
        print(f"ALL PASSED ({won}/{total})")
        return 0
    print(f"FAILED: {total - won} of {total}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
