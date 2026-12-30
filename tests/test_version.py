"""Package version smoke test."""

from hoop_vision import __version__


def test_version() -> None:
    """Published version matches the 0.11.1 package SemVer."""
    assert __version__ == "0.11.1"
