"""Vector+ Image Builder — FastAPI entry.

Line-1 truststore inject is load-bearing: Norton (or any local TLS-intercepting
security suite) breaks Docling / EasyOCR model downloads without it. Learned
2026-07-03 during the benchmark run.
"""
# ruff: noqa: E402
from __future__ import annotations

import truststore
truststore.inject_into_ssl()

import atexit
import logging
import signal
import socket
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# When run as `python image-builder/main.py`, only the script's parent lands on
# sys.path. Add it explicitly so sibling modules import cleanly under both
# `python main.py` and PyInstaller onefile launch.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import auth
import config
import manifest
from ocr_service import run_ocr


LOG_DIR = config.VECTOR_PLUS_DIR / "logs"
LOG_PATH = LOG_DIR / "image-builder.log"

CORS_ORIGINS = [
    "https://project-you.app",
    "http://localhost:5173",
]

PORT_RANGE = range(7879, 7889)  # 10 ports: 7879..7888

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB per spec

SUPPORTED_FORMATS = ["pdf", "png", "jpg", "jpeg", "tiff", "webp", "bmp", "heic"]

_log = logging.getLogger("image-builder")


def _setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        LOG_PATH, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s"
    ))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    stream = logging.StreamHandler(sys.stdout)
    stream.setLevel(logging.INFO)
    stream.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root.addHandler(stream)


def _find_free_port() -> int:
    for port in PORT_RANGE:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit(
        f"All ports {PORT_RANGE.start}..{PORT_RANGE.stop - 1} are in use. "
        "Close whatever is holding one and retry."
    )


def _banner(token: str, port: int) -> None:
    bar = "=" * 64
    print(bar)
    print("Vector+ Image Builder - pairing code:")
    print(f"    {token}")
    print("Paste this into Vector+ Studio's \"Connect to Desktop Builders\"")
    print("prompt to authorize the web app to send OCR requests.")
    print(bar)
    print(f"  URL:       http://127.0.0.1:{port}")
    print(f"  Log:       {LOG_PATH}")
    print(f"  Version:   {config.VERSION}")
    print(bar)
    print("Endpoints:")
    print(f"  GET  http://127.0.0.1:{port}/health           (no auth)")
    print(f"  GET  http://127.0.0.1:{port}/capabilities     (no auth)")
    print(f"  POST http://127.0.0.1:{port}/pair             (no auth)")
    print(f"  POST http://127.0.0.1:{port}/ocr              (bearer token)")
    print(bar)
    print("Ctrl+C to stop.")
    sys.stdout.flush()


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def build_app(token: str, port: int) -> FastAPI:
    app = FastAPI(title="Vector+ Image Builder", version=config.VERSION)

    # CORS first so preflight responses carry the right headers on 401 paths.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(auth.BearerAuthMiddleware, expected_token=token)

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": config.VERSION, "exe": "image-builder"}

    @app.get("/capabilities")
    async def capabilities():
        return {
            "exe": "image-builder",
            "version": config.VERSION,
            "capabilities": ["ocr"],
            "port": port,
            "supported_formats": SUPPORTED_FORMATS,
        }

    @app.post("/pair")
    async def pair(request: Request):
        return await auth.handle_pair(request, token)

    @app.post("/ocr")
    async def ocr(
        request: Request,
        file: UploadFile = File(...),
        include_graphics: str | None = Form(default=None, alias="options.include_graphics"),
        include_tables: str | None = Form(default=None, alias="options.include_tables"),
        max_pages: str | None = Form(default=None, alias="options.max_pages"),
    ):
        try:
            data = await file.read()
        except Exception as e:
            return JSONResponse({"error": "upload read failed", "detail": str(e)}, status_code=400)

        if not data:
            return JSONResponse({"error": "empty file"}, status_code=400)

        if len(data) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                {"error": "file too large", "detail": f"limit {MAX_UPLOAD_BYTES} bytes"},
                status_code=413,
            )

        try:
            mp = int(max_pages) if max_pages else 100
        except ValueError:
            mp = 100

        filename = file.filename or "upload.bin"

        _log.info(
            "ocr request filename=%s size=%d include_graphics=%s include_tables=%s max_pages=%s",
            filename, len(data),
            include_graphics, include_tables, max_pages,
        )

        try:
            result = run_ocr(
                data,
                filename,
                include_graphics=_parse_bool(include_graphics, True),
                include_tables=_parse_bool(include_tables, True),
                max_pages=mp,
            )
        except ValueError as e:
            _log.warning("ocr rejected: %s", e)
            return JSONResponse({"error": "docling_error", "detail": str(e)}, status_code=400)
        except Exception as e:
            _log.exception("ocr failed")
            return JSONResponse(
                {"error_type": "docling_error", "detail": str(e).splitlines()[0] if str(e) else "unknown"},
                status_code=500,
            )

        return JSONResponse(result)

    return app


def main() -> None:
    _setup_logging()
    log = logging.getLogger("image-builder")

    config.load()
    token = auth.load_or_create_token()
    port = _find_free_port()
    config.update(image_builder_port=port, image_builder_version=config.VERSION)

    manifest.write(port)
    atexit.register(manifest.clear)

    def _graceful(signum, frame):  # noqa: ARG001
        manifest.clear()
        sys.exit(0)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _graceful)
        except (ValueError, OSError):
            pass  # SIGTERM unavailable on Windows main thread in some contexts

    app = build_app(token, port)
    _banner(token, port)
    log.info("image-builder starting on 127.0.0.1:%d", port)

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
