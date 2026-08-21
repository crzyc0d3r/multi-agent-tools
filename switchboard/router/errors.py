"""The OpenAI error envelope. Written BEFORE any route handler, deliberately.

The OpenAI API has no capability-discovery mechanism at all -- /v1/models carries
five fields and none describe what the model can do. Clients discover
capabilities by sending a parameter and PARSING THE FAILURE. That makes a
spec-exact envelope load-bearing rather than cosmetic:

    {"error": {"type": ..., "message": ..., "param": ..., "code": ...}}

All four inner fields must be present, including as explicit nulls. FastAPI's
default {"detail": ...} breaks every OpenAI SDK, so the exception handlers are
overridden before the app has any routes to raise from.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class SwitchboardError(Exception):
    """Base for anything that must reach the client as an OpenAI error object."""

    status_code = 500
    type = "api_error"
    code: str | None = None
    param: str | None = None

    def __init__(self, message: str, *, param: str | None = None, code: str | None = None,
                 status_code: int | None = None, extra: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        if param is not None:
            self.param = param
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.extra = extra or {}


class InvalidRequestError(SwitchboardError):
    status_code = 400
    type = "invalid_request_error"


class NoFeasibleModel(SwitchboardError):
    """Stage 2 eliminated every candidate.

    This is a 400, not a 503: the request asked for a combination of context,
    modality, schema, residency and lane that no endpoint in the catalog can
    satisfy. The eliminations are returned so the caller can see WHICH
    constraint did it -- otherwise "no model available" is unactionable.
    """

    status_code = 400
    type = "invalid_request_error"
    code = "no_feasible_model"


class UpstreamError(SwitchboardError):
    status_code = 502
    type = "api_error"
    code = "upstream_error"


class BudgetExceeded(SwitchboardError):
    """A spend cap. Never retried, and never silently failed over -- the caller
    must see this rather than have it absorbed as a slow request."""

    status_code = 402
    type = "invalid_request_error"
    code = "budget_exceeded"


class PolicyRefusal(SwitchboardError):
    """An upstream refusal on policy grounds, surfaced verbatim.

    Deliberately NOT retried elsewhere: silently failing a policy refusal over to
    another provider is policy laundering, a ToS risk, and it corrupts the eval
    by recording a refusal as a success on a different endpoint.
    """

    status_code = 400
    type = "invalid_request_error"
    code = "policy_refusal"


def error_body(message: str, type_: str, param: str | None, code: str | None,
               extra: dict[str, Any] | None = None) -> dict:
    """All four inner fields, always present, explicit nulls included."""
    err: dict[str, Any] = {"message": message, "type": type_, "param": param, "code": code}
    if extra:
        err.update(extra)
    return {"error": err}


# Status -> OpenAI error `type`, for exceptions that did not come from us.
_TYPE_BY_STATUS = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(SwitchboardError)
    async def _switchboard(_: Request, exc: SwitchboardError):
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(exc.message, exc.type, exc.param, exc.code, exc.extra),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(
                str(exc.detail),
                _TYPE_BY_STATUS.get(exc.status_code, "api_error"),
                None,
                None,
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        # FastAPI's default here is a list under "detail", which no OpenAI SDK can
        # read. Collapse to the first offending field so `param` is usable.
        first = (exc.errors() or [{}])[0]
        loc = [p for p in first.get("loc", ()) if p != "body"]
        return JSONResponse(
            status_code=400,
            content=error_body(
                first.get("msg", "invalid request"),
                "invalid_request_error",
                ".".join(str(p) for p in loc) or None,
                None,
            ),
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        # Never leak an internal traceback into the envelope; the SDK surfaces
        # `message` straight to end users.
        return JSONResponse(
            status_code=500,
            content=error_body("internal error", "api_error", None, "internal_error"),
        )
