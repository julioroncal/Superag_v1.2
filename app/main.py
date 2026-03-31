"""SupeRAG — FastAPI application entry point.

Includes session-based authentication middleware:
- /auth/* routes are public (login, check)
- /static/* and /login are public
- /api/* requires either session cookie or X-API-Key header
- / requires session cookie (redirects to /login if missing)
"""

import logging
import warnings
from contextlib import asynccontextmanager

# Suppress Pydantic NotRequired warnings from langgraph/langchain internals
warnings.filterwarnings("ignore", message="typing.NotRequired is not a Python type")

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware
from pathlib import Path

from app.api.routes import router
from app.api.auth_routes import router as auth_router, SESSION_COOKIE
from app.api.skill_routes import router as skill_router
from app.config import get_settings
from app.services.user_store import validate_session

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


# ---------------------------------------------------------------------------
# Session auth middleware
# ---------------------------------------------------------------------------

# Paths that don't require authentication
_PUBLIC_PREFIXES = ("/auth/", "/static/", "/login", "/favicon.ico")


class SessionAuthMiddleware(BaseHTTPMiddleware):
    """Redirect unauthenticated browser requests to /login.

    API requests (with X-API-Key header) bypass this middleware —
    they are handled by the existing verify_api_key dependency.
    """

    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        # Public paths — no auth needed
        if any(path.startswith(p) for p in _PUBLIC_PREFIXES):
            return await call_next(request)

        # API requests with X-API-Key can bypass session check.
        # Actual key validation is enforced by route dependencies.
        if path.startswith("/api/") and request.headers.get("x-api-key"):
            return await call_next(request)

        # Check session cookie
        token = request.cookies.get(SESSION_COOKIE, "")
        user = validate_session(token) if token else None

        if user is not None:
            # Attach user to request state for downstream use
            request.state.user = user
            return await call_next(request)

        # For API calls from frontend without valid session → 401
        if path.startswith("/api/"):
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=401,
                content={"detail": "Sessão expirada. Faça login novamente."},
            )

        # Browser navigation → redirect to login
        return RedirectResponse(url="/login", status_code=302)


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── startup ──
    from app.services.tracing import is_enabled
    from app.services.response_feedback_store import init_store as init_feedback_store
    init_feedback_store()
    if is_enabled():
        log.info("Langfuse tracing active")
    yield
    # ── shutdown ──
    from app.services.tracing import flush
    flush()


app = FastAPI(
    title="SupeRAG",
    description="Super RAG powered by Gaiotto",
    version="1.0.0",
    lifespan=lifespan,
)

# Add session middleware
app.add_middleware(SessionAuthMiddleware)

# Auth routes (public, no API key needed)
app.include_router(auth_router)

# API routes (protected by verify_api_key for programmatic access)
app.include_router(router, prefix="/api")
app.include_router(skill_router, prefix="/api")

# Static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/login")
async def serve_login():
    return FileResponse(str(STATIC_DIR / "login.html"))


@app.get("/")
async def serve_frontend():
    return FileResponse(str(STATIC_DIR / "default.html"))


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run("app.main:app", host=settings.app_host, port=settings.app_port, reload=True)
