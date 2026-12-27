"""Playwright checks for the fixture Jumpshot Creator page."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from playwright.sync_api import Page, expect

from hoop_vision.versioning import new_run_id

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = Path(__file__).resolve().parent / "goldens" / "jumpshot_creator.png"
ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "ui"
# Mean absolute RGB difference on a 0-255 scale. Streamlit chrome can jitter slightly.
PIXEL_DIFF_THRESHOLD = 12.0
VIEWPORT = {"width": 1000, "height": 1300}


def _mean_abs_diff(actual_path: Path, golden_path: Path) -> float:
    actual = cv2.imread(str(actual_path), cv2.IMREAD_COLOR)
    golden = cv2.imread(str(golden_path), cv2.IMREAD_COLOR)
    if actual is None or golden is None:
        raise AssertionError("could not read screenshot or golden PNG")
    if actual.shape != golden.shape:
        raise AssertionError(
            f"screenshot shape {actual.shape} does not match golden shape {golden.shape}"
        )
    delta = np.abs(actual.astype(np.float32) - golden.astype(np.float32))
    return float(np.mean(delta))


def test_fixture_page_shows_required_regions(page: Page, streamlit_url: str) -> None:
    """Fixture page shows title, upload, composite, notes, playback, and warning."""
    page.set_viewport_size(VIEWPORT)
    page.goto(streamlit_url, wait_until="networkidle")
    expect(page.get_by_text("HoopVision").first).to_be_visible()
    expect(page.get_by_text("Jumpshot Creator").first).to_be_visible()
    expect(page.get_by_text("Upload a jumpshot clip")).to_be_visible()
    expect(page.get_by_text("Source type")).to_be_visible()
    expect(page.get_by_text("Shooting side")).to_be_visible()
    expect(page.get_by_text("Composite card")).to_be_visible()
    expect(page.get_by_text("Base: curry")).to_be_visible()
    expect(page.get_by_text("Upper: booker")).to_be_visible()
    expect(page.get_by_text("Coaching notes")).to_be_visible()
    expect(page.get_by_text("knee bend is shallower than curry")).to_be_visible()
    expect(page.get_by_text("Dual playback")).to_be_visible()
    expect(page.get_by_text("You")).to_be_visible()
    expect(page.get_by_text("Match")).to_be_visible()
    expect(page.get_by_text("This clip may be unscorable.")).to_be_visible()
    slider = page.get_by_role("slider")
    expect(slider).to_be_visible()
    slider.focus()
    page.keyboard.press("ArrowRight")
    expect(page.get_by_text("You")).to_be_visible()
    expect(page.get_by_text("Match")).to_be_visible()


def test_fixture_page_matches_golden_screenshot(page: Page, streamlit_url: str) -> None:
    """Save a page screenshot and compare it with the golden under the pixel-diff threshold."""
    page.set_viewport_size(VIEWPORT)
    page.goto(streamlit_url, wait_until="networkidle")
    expect(page.get_by_text("Base: curry")).to_be_visible()

    run_id = new_run_id()
    run_dir = ARTIFACT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    screenshot_path = run_dir / "jumpshot_creator.png"
    page.screenshot(path=str(screenshot_path), full_page=True, animations="disabled")

    if not GOLDEN_PATH.is_file():
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_bytes(screenshot_path.read_bytes())
        pytest.fail(
            f"wrote missing golden {GOLDEN_PATH}; re-run to compare with "
            f"pixel-diff threshold {PIXEL_DIFF_THRESHOLD}"
        )

    diff = _mean_abs_diff(screenshot_path, GOLDEN_PATH)
    assert diff <= PIXEL_DIFF_THRESHOLD, (
        f"pixel diff {diff:.3f} exceeds threshold {PIXEL_DIFF_THRESHOLD}; "
        f"screenshot={screenshot_path} golden={GOLDEN_PATH}"
    )
