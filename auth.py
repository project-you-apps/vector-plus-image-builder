"""Bearer-token auth — SHARED with Cart Builder.

Token lives in `~/.vector-plus/token`. If Cart Builder already generated one,
we reuse it so a single pairing unlocks both Builders. If not, we generate.
Middleware exempts /health, /capabilities, /pair — first two must be reachable
pre-pairing so the web app can detect the running exe; /pair is the handshake.
"""
from __future__ import annotations

import hmac
import logging
import secrets

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from config import VECTOR_PLUS_DIR

TOKEN_PATH = VECTOR_PLUS_DIR / "token"
UNAUTHENTICATED_PATHS = {"/health", "/capabilities", "/pair"}

_log = logging.getLogger(__name__)


def load_or_create_token() -> str:
    VECTOR_PLUS_DIR.mkdir(parents=True, exist_ok=True)
    if TOKEN_PATH.exists():
        existing = TOKEN_PATH.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    token = secrets.token_urlsafe(24)
    TOKEN_PATH.write_text(token, encoding="utf-8")
    try:
        # POSIX 0600; on Windows this is a no-op-ish but harmless.
        TOKEN_PATH.chmod(0o600)
    except OSError:
        pass
    return token


def verify_token(token: str, expected: str) -> bool:
    if not token or not expected:
        return False
    return hmac.compare_digest(token, expected)


class BearerAuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, expected_token: str):
        super().__init__(app)
        self._expected = expected_token

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)
        if request.url.path in UNAUTHENTICATED_PATHS:
            return await call_next(request)

        header = request.headers.get("authorization", "")
        prefix = "Bearer "
        if not header.startswith(prefix):
            return JSONResponse({"error": "missing bearer token"}, status_code=401)
        token = header[len(prefix):].strip()
        if not verify_token(token, self._expected):
            return JSONResponse({"error": "invalid token"}, status_code=401)

        return await call_next(request)


async def handle_pair(request: Request, expected_token: str) -> JSONResponse:
    try:
        payload = await request.json()
    except ValueError:
        return JSONResponse({"error": "invalid json"}, status_code=400)
    supplied = (payload or {}).get("token", "")
    if not verify_token(supplied, expected_token):
        return JSONResponse({"error": "invalid token"}, status_code=401)
    return JSONResponse({"paired": True})
