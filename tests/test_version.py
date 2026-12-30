"""Package version smoke test."""

from hoop_vision import __version__


def test_version() -> None:
    """Published version matches the 0.10.0 package SemVer."""
    assert __version__ == "0.10.0"
