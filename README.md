# Vector+ Image Builder

Local HTTP server (Python + FastAPI + Docling) that exposes `POST /ocr` on `127.0.0.1:7879`. Accepts an image or PDF, returns Markdown plus structured graphic and table extraction. Second member of the Vector+ Builder family (after Cart Builder).

Cart Builder detects images and scanned PDFs and delegates OCR here before threading the resulting Markdown through the normal chunk-embed-write pipeline. Files never leave your machine.

## Run from source (development)

```
cd image-builder
pip install -r requirements.txt
python main.py
```

First `/ocr` call downloads Docling layout / table / formula models plus EasyOCR weights (~1-3 minutes on typical connection). Subsequent calls start instantly.

## Package as onefile exe (deferred to Day 2+)

```
cd image-builder
pyinstaller vector-plus-image-builder.spec
```

Produces `dist/vector-plus-image-builder.exe`. Docling's transitive deps (torch, transformers, opencv) make this heavier than Cart Builder — expect 3.5-4 GB. Slimming is its own project.

## Smoke test

With the exe (or `python main.py`) running, in a second terminal:

```
python smoke_test.py            # auth + endpoint sanity checks
python smoke_test.py --build    # + POST /ocr on the 8-doc benchmark set
python smoke_test.py --file X   # OCR a single arbitrary file, dump summary
```

## Runtime state (all under `~/.vector-plus/`)

- `token` — bearer token, **shared with Cart Builder** (one pairing unlocks both Builders)
- `config.json` — shared config; Image Builder only touches its own fields
- `installed/image-builder.json` — this Builder's manifest for future Suite-launcher discovery
- `logs/image-builder.log` — rotates at 10 MB
- `tmp/ocr-uploads/` — working area for multipart POSTs

## Endpoints

**Unauthenticated:**

- `GET  /health` — health + version
- `GET  /capabilities` — advertises `ocr` + supported formats
- `POST /pair` — verifies pasted token

**Bearer-token gated:**

- `POST /ocr` — multipart upload; body: `file`, plus optional `options.include_graphics`, `options.include_tables`, `options.max_pages`. Returns Markdown + graphics (with base64 PNG bytes) + HTML-encoded tables.

## Architecture

- **Path A**: local HTTP server on `127.0.0.1:7879`. Web frontend and Cart Builder detect via `/health` ping.
- **Docling + EasyOCR**: MIT-licensed, benchmark-winning backend as of 2026-07-03.
- **Truststore**: `truststore.inject_into_ssl()` runs at import time so Norton-style TLS interception doesn't break model downloads.

## Formula recognition (opt-in on CPU)

The spec calls for formula recognition (LaTeX output via Docling's CodeFormulaV2 VLM). It is **disabled by default** because on CPU the model spends ~30 sec per formula-region — a 10-page paper with a dozen formulas turns into 5-10 minutes. Enable it once GPU acceleration is available:

```
set VECTOR_PLUS_ENABLE_FORMULA_VLM=1   # cmd
$env:VECTOR_PLUS_ENABLE_FORMULA_VLM=1  # PowerShell
export VECTOR_PLUS_ENABLE_FORMULA_VLM=1  # bash
```

Table structure, graphic extraction, and OCR still run either way — only the LaTeX pass is gated.

## Related

- [Vector+ Studio](https://github.com/project-you-apps/vector-plus-studio) — the web app + backend
- [Vector+ Desktop Builder](../desktop-builder/README.md) — sibling exe (Cart Builder)

## License

Same as Vector+ Studio.
