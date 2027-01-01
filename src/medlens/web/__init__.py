"""Serve the packaged research page and only its static assets on the local API."""

from importlib.resources import files

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from ..source_integrity import STATUS_LABELS
from ..synthesis_contract import FALLBACKS, KINDS, LIMITS, SIGNALS
from ..verification import REASONS

router = APIRouter(include_in_schema=False)
_ASSETS = {"app.css": "text/css", "app.mjs": "text/javascript", "client.mjs": "text/javascript",
           "explorer.mjs": "text/javascript",
           "result.mjs": "text/javascript", "presentation.mjs": "text/javascript", "mark.svg": "image/svg+xml"}
_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
                                "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


@router.get("/")
def index():
    return Response(files(__package__).joinpath("index.html").read_bytes(),
                    media_type="text/html", headers=_HEADERS)


@router.get("/assets/{name}")
def asset(name: str):
    if name == "labels.json":
        return JSONResponse({"reasons": REASONS, "limits": LIMITS, "signals": SIGNALS,
                             "kinds": KINDS, "fallbacks": FALLBACKS, "flags": STATUS_LABELS}, headers=_HEADERS)
    if name not in _ASSETS:
        raise HTTPException(404)
    return Response(files(__package__).joinpath(name).read_bytes(), media_type=_ASSETS[name], headers=_HEADERS)
