"""
HTTP access logging: one line per request with status and duration.
Use logger name `app.api_access` to filter in log files.
"""
import logging
import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

log = logging.getLogger("app.api_access")


class AccessLogMiddleware(BaseHTTPMiddleware):
    """Log every API call after the response is produced (or on exception)."""

    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        method = request.method
        url = request.url
        path_qs = url.path
        if url.query:
            path_qs = f"{path_qs}?{url.query}"
        client = request.client.host if request.client else "-"

        try:
            response = await call_next(request)
        except Exception as e:
            ms = (time.perf_counter() - start) * 1000
            log.error(
                "API %s %s -> EXCEPTION %s after %.2fms client=%s",
                method,
                path_qs,
                type(e).__name__,
                ms,
                client,
                exc_info=True,
            )
            raise

        ms = (time.perf_counter() - start) * 1000
        status = response.status_code
        if status >= 500:
            log.error(
                "API %s %s -> %s after %.2fms client=%s",
                method,
                path_qs,
                status,
                ms,
                client,
            )
        elif status >= 400:
            log.warning(
                "API %s %s -> %s after %.2fms client=%s",
                method,
                path_qs,
                status,
                ms,
                client,
            )
        else:
            log.info(
                "API %s %s -> %s after %.2fms client=%s",
                method,
                path_qs,
                status,
                ms,
                client,
            )
        return response
