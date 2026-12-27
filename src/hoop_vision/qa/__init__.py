"""Visual QA metrics, contact sheets, and PASS/FAIL reports."""

from hoop_vision.qa.evaluate import evaluate_run, evaluate_synthetic_run
from hoop_vision.qa.report import QaReport
from hoop_vision.qa.thresholds import DEFAULT_THRESHOLDS, QaThresholds

__all__ = [
    "DEFAULT_THRESHOLDS",
    "QaReport",
    "QaThresholds",
    "evaluate_run",
    "evaluate_synthetic_run",
]
