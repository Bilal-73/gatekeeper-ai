"""
app/core/request_context.py

Gives every incoming /verify call a short unique request_id that
automatically shows up on every log line produced while handling it,
including lines from services running inside a worker thread rather than
the main event loop — so concurrent kiosk requests don't interleave into
unreadable logs.
"""

import asyncio
import contextvars
import logging
import uuid
from functools import partial

_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="--------"
)


def new_request_id() -> str:
    request_id = uuid.uuid4().hex[:8]
    _request_id_var.set(request_id)
    return request_id


def get_request_id() -> str:
    return _request_id_var.get()


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()
        return True


async def run_blocking(executor, fn, *args):
    """Run a blocking ML call in `executor` while carrying the active
    request_id (and other contextvars) into that thread."""
    loop = asyncio.get_event_loop()
    ctx = contextvars.copy_context()
    return await loop.run_in_executor(executor, lambda: ctx.run(partial(fn, *args)))
