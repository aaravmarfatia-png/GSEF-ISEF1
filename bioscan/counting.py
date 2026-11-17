"""Cell counts and contamination.

contamination = Chlorella vulgaris / (Arthrospira platensis + Chlorella vulgaris)
"""

from dataclasses import dataclass

from . import config, status


def contamination_ratio(target, contaminant):
    if target < 0 or contaminant < 0:
        raise ValueError(f"counts can't be negative (target={target}, contaminant={contaminant})")
    total = target + contaminant
    if total == 0:
        return 0.0
    return contaminant / total


def is_critical(ratio, threshold=config.ALERT_THRESHOLD):
    return ratio >= threshold


def status_for(target, contaminant, threshold=config.ALERT_THRESHOLD):
    # An empty slide gets its own status so it is never shown as a healthy culture.
    if target + contaminant == 0:
        return status.NO_CELLS
    if is_critical(contamination_ratio(target, contaminant), threshold):
        return status.CRITICAL
    return status.OKAY


@dataclass
class CellCounts:
    target: int = 0
    contaminant: int = 0
    other: int = 0      # unexpected class ids; should stay 0 with a two-class model

    def add(self, detections):
        for d in detections:
            if d.class_id == config.TARGET_CLASS_ID:
                self.target += 1
            elif d.class_id == config.CONTAMINANT_CLASS_ID:
                self.contaminant += 1
            else:
                self.other += 1

    @property
    def total(self):
        return self.target + self.contaminant

    @property
    def ratio(self):
        return contamination_ratio(self.target, self.contaminant)

    def status(self, threshold=config.ALERT_THRESHOLD):
        return status_for(self.target, self.contaminant, threshold)
