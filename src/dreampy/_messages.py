"""
Progress messages.

dreampy reports progress and summaries through the logger named "dreampy",
at level INFO, and problems through the warnings module. The package installs
a NullHandler on that logger and nothing else: it never configures the root
logger, never turns propagation off and never changes a level for longer than
one call.

verbose=True on a public function is a convenience for a caller who has not
configured logging. For the length of that call the "dreampy" logger is
enabled for INFO, and its messages are written to standard error unless a
handler that would receive them is already installed, on that logger or on
one above it. Both are undone when the call returns or raises.

With verbose=False the messages are still logged. A caller who has enabled
INFO for the "dreampy" logger receives them through their own handlers.
"""

from __future__ import annotations

import contextlib
import logging
import sys

logger = logging.getLogger("dreampy")
logger.addHandler(logging.NullHandler())


def _has_real_handler(log: logging.Logger) -> bool:
    """Whether a record of this logger would reach a handler that writes it."""
    current: logging.Logger | None = log
    while current is not None:
        if any(not isinstance(handler, logging.NullHandler) for handler in current.handlers):
            return True
        if not current.propagate:
            return False
        current = current.parent
    return False


@contextlib.contextmanager
def progress_messages(verbose: bool):
    """Show the messages of the "dreampy" logger for the length of a call."""
    if not verbose:
        yield
        return
    previous_level = logger.level
    raised = not logger.isEnabledFor(logging.INFO)
    if raised:
        logger.setLevel(logging.INFO)
    handler = None
    if not _has_real_handler(logger):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    try:
        yield
    finally:
        if handler is not None:
            logger.removeHandler(handler)
        if raised:
            logger.setLevel(previous_level)
