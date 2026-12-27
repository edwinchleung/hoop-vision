"""Jumpshot Creator view helpers, fixture upload, and catalog writes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from hoop_vision.app.pipeline import fixture_pose_arrays, process_upload
from hoop_vision.app.view import (
    coaching_notes,
    composite_card,
    dual_playback_frames,
    fixture_match_result,
    quality_warning,
)
from hoop_vision.data import list_shots, load_shot
from hoop_vision.match.match import CoachingDeltas, MatchResult

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "hoop_vision" / "app" / "main.py"


def _match(
    base_player_id: str = "curry",
    upper_player_id: str = "booker",
    coaching: tuple[str, ...] = ("knee bend is shallower than curry",),
) -> MatchResult:
    return MatchResult(
        base_player_id=base_player_id,
        upper_player_id=upper_player_id,
        base_distance=0.1,
        upper_distance=0.2,
        base_dtw_path=((0, 0), (1, 1)),
        upper_dtw_path=((0, 0), (1, 1)),
        deltas=CoachingDeltas(
            hip_drop=0.01,
            stance_width=0.01,
            knee_flexion_mean=1.0,
            elbow_flare=0.01,
            set_point_height=0.01,
            release_angle=1.0,
            wrist_path_mean=0.01,
            coaching=coaching,
        ),
    )


def test_composite_card_shows_base_and_upper_players() -> None:
    """The composite card names the Base match player and Upper match player."""
    card = composite_card(_match())
    assert card.base_player_id == "curry"
    assert card.upper_player_id == "booker"
    assert "curry" in card.base_label.lower()
    assert "booker" in card.upper_label.lower()


def test_coaching_notes_come_from_match_result() -> None:
    """Coaching notes are the structured strings from MatchResult."""
    notes = coaching_notes(_match(coaching=("set point is lower than booker",)))
    assert notes == ("set point is lower than booker",)


def test_fixture_match_is_curry_base_and_booker_upper() -> None:
    """CPU fixture results use Curry Base and Booker Upper."""
    result = fixture_match_result()
    assert result.base_player_id == "curry"
    assert result.upper_player_id == "booker"
    assert result.deltas.coaching


@pytest.mark.parametrize(
    ("flags", "labels"),
    [
        (("cropped_body",), {}),
        (("occluded",), {}),
        (("frontal",), {}),
        ((), {"camera_view": "frontal"}),
        (("low_confidence",), {}),
        (("missing_joints",), {}),
    ],
)
def test_quality_warning_for_unscorable_clips(
    flags: tuple[str, ...],
    labels: dict[str, str],
) -> None:
    """Frontal, cropped, occluded, or existing quality flags warn the clip may be unscorable."""
    warning = quality_warning(flags, labels)
    assert warning is not None
    assert "unscorable" in warning.lower()


def test_quality_warning_absent_for_clean_sideline_clip() -> None:
    """A sideline clip with no quality flags has no unscorable warning."""
    assert quality_warning((), {"camera_view": "sideline"}) is None


def test_dual_playback_frames_are_synced_overlay_sequences() -> None:
    """User and match playback are equal-length skeleton overlay sequences."""
    pose = fixture_pose_arrays()
    user_frames, match_frames = dual_playback_frames(
        pose["keypoints_2d"],
        pose["scores"],
        pose["keypoints_2d"],
        pose["scores"],
    )
    assert user_frames.shape[0] == match_frames.shape[0] == pose["keypoints_2d"].shape[0]
    assert user_frames.ndim == 4 and user_frames.shape[-1] == 3
    assert match_frames.shape == user_frames.shape
    assert user_frames.dtype == np.uint8


def test_process_upload_writes_catalog_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every processed upload writes a catalog row and a versioned shot record."""
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    result = process_upload(
        b"fixture-bytes",
        "clip.mp4",
        processed_root=processed_root,
        catalog_path=catalog_path,
        shot_id="upload-001",
    )

    rows = list_shots(catalog_path=catalog_path)
    assert len(rows) == 1
    assert rows[0].shot_id == "upload-001"
    assert rows[0].run_id == result.record.meta.run_id

    loaded = load_shot(
        "upload-001",
        result.record.meta.run_id,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    assert loaded.meta.schema_version
    assert loaded.meta.pipeline_version
    assert loaded.meta.git_sha
    assert loaded.keypoints_2d.shape[1] == 17


def test_process_upload_returns_fixture_match_and_playback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upload processing returns the fixture composite and dual playback frames."""
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    result = process_upload(
        b"fixture-bytes",
        "clip.mp4",
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
        shot_id="upload-002",
    )
    assert result.match.base_player_id == "curry"
    assert result.match.upper_player_id == "booker"
    assert result.user_frames.shape[0] == result.match_frames.shape[0]
    assert result.user_frames.shape[0] > 0


def test_fixture_app_shows_required_ui_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixture mode renders title, upload, composite, notes, playback, and warning."""
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    app = AppTest.from_file(str(APP_PATH), default_timeout=10)
    app.run()
    assert not app.exception

    texts = " ".join(
        [
            *(item.value for item in app.title),
            *(item.value for item in app.header),
            *(item.value for item in app.subheader),
            *(item.value for item in app.markdown),
            *(item.value for item in app.caption),
            *(item.value for item in app.warning),
            *(item.value for item in app.info),
        ]
    ).lower()
    assert "hoopvision" in texts or "jumpshot creator" in texts
    assert app.get("file_uploader")
    assert "curry" in texts
    assert "booker" in texts
    assert "base" in texts
    assert "upper" in texts
    assert "coaching" in texts
    assert "unscorable" in texts
    assert app.get("slider") or "playback" in texts
