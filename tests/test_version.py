"""Package version smoke test."""

from hoop_vision import __version__


def test_version() -> None:
    """Published version matches the scaffold SemVer."""
    assert __version__ == "0.1.0"
