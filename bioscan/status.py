"""The status words the display is allowed to show. Add new ones here only."""

import logging

log = logging.getLogger(__name__)

IDLE = "idle"
SCANNING = "scanning"
OKAY = "okay"
CRITICAL = "critical"
NO_CELLS = "no cells"
ERROR = "error"

APPROVED = frozenset({IDLE, SCANNING, OKAY, CRITICAL, NO_CELLS, ERROR})


def safe_status(word):
    """Return `word` if it's approved, otherwise "error" so the display always gets a known value."""
    if isinstance(word, str) and word in APPROVED:
        return word
    log.warning("Unknown status %r, showing %r instead", word, ERROR)
    return ERROR
