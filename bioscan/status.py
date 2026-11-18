import logging

log = logging.getLogger(__name__)

IDLE = "idle"
SCANNING = "scanning"
OKAY = "okay"
CRITICAL = "critical"
NO_CELLS = "no cells"
ERROR = "error"

APPROVED = frozenset({IDLE, SCANNING, OKAY, CRITICAL, NO_CELLS, ERROR})

STARTING = "starting"
WAITING = "waiting"
PAUSED = "paused"
STOPPING = "stopping"

ACTIVITIES = frozenset({IDLE, STARTING, SCANNING, WAITING, PAUSED, STOPPING})


def safe_status(word):
    if isinstance(word, str) and word in APPROVED:
        return word
    log.warning("Unknown status %r, showing %r instead", word, ERROR)
    return ERROR


def safe_activity(word):
    if isinstance(word, str) and word in ACTIVITIES:
        return word
    log.warning("Unknown activity %r, showing %r instead", word, IDLE)
    return IDLE
