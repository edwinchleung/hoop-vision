"""Thread click_frame and jersey cues through API, sidecar, manifest, and preview."""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient


def test_parse_sidecar_optional_lock_cues(tmp_path: Path) -> None:
    from hoop_vision.library.sidecar import load_inbox_sidecar

    path = tmp_path / "clip.json"
    path.write_text(
        """
{
  "player_id": "curry",
  "player_name": "Stephen Curry",
  "source_type": "broadcast",
  "shooting_side": "right",
  "source_url": "https://example.com",
  "jersey_number": 30,
  "click_frame": 2,
  "team_color": "home"
}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    sidecar = load_inbox_sidecar(path, folder_player_id="curry")
    assert sidecar.lock_cues.jersey_number == 30
    assert sidecar.lock_cues.click_frame == 2
    assert sidecar.lock_cues.team_color == "home"


def test_parse_sidecar_rejects_non_numeric_click(tmp_path: Path) -> None:
    from hoop_vision.library.sidecar import SidecarError, load_inbox_sidecar

    path = tmp_path / "clip.json"
    path.write_text(
        """
{
  "player_id": "curry",
  "player_name": "Stephen Curry",
  "source_type": "phone",
  "shooting_side": "right",
  "source_url": "https://example.com",
  "click_x": "left",
  "click_y": 20
}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SidecarError, match="click_x"):
        load_inbox_sidecar(path, folder_player_id="curry")


def test_parse_sidecar_rejects_bad_jersey(tmp_path: Path) -> None:
    from hoop_vision.library.sidecar import SidecarError, load_inbox_sidecar

    path = tmp_path / "clip.json"
    path.write_text(
        """
{
  "player_id": "curry",
  "player_name": "Stephen Curry",
  "source_type": "phone",
  "shooting_side": "right",
  "source_url": "https://example.com",
  "jersey_number": 100
}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SidecarError, match="jersey_number"):
        load_inbox_sidecar(path, folder_player_id="curry")


def test_manifest_optional_lock_cues(tmp_path: Path) -> None:
    from hoop_vision.match.build import load_library_manifest

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        """
{
  "players": [
    {
      "player_id": "curry",
      "clip": "curry.mp4",
      "source_type": "phone",
      "click_x": 10.0,
      "click_y": 20.0,
      "click_frame": 1,
      "jersey_number": 30
    }
  ]
}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    clips = load_library_manifest(manifest)
    assert len(clips) == 1
    assert clips[0].click_xy == (10.0, 20.0)
    assert clips[0].click_frame == 1
    assert clips[0].jersey_number == 30


def test_preview_non_zero_frame(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    from hoop_vision.api.preview import jpeg_from_video_bytes

    video_path = tmp_path / "two.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (32, 32),
    )
    first = np.zeros((32, 32, 3), dtype=np.uint8)
    first[:, :] = (10, 10, 10)
    second = np.zeros((32, 32, 3), dtype=np.uint8)
    second[:, :] = (200, 200, 200)
    writer.write(first)
    writer.write(second)
    writer.release()

    jpeg0, count, fps = jpeg_from_video_bytes(video_path.read_bytes(), frame_index=0)
    jpeg1, _, _ = jpeg_from_video_bytes(video_path.read_bytes(), frame_index=1)
    assert count == 2
    assert fps == 30.0
    assert jpeg0 != jpeg1


def test_preview_rejects_out_of_range_frame(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    from hoop_vision.api.preview import jpeg_from_video_bytes

    video_path = tmp_path / "one.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (16, 16),
    )
    writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
    writer.release()

    with pytest.raises(ValueError, match="out of range"):
        jpeg_from_video_bytes(video_path.read_bytes(), frame_index=3)


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    from hoop_vision.api import create_app

    return TestClient(create_app())


def test_upload_passes_lock_cues_to_pipeline(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_process_upload(*_args, **kwargs):  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        from hoop_vision.app.pipeline import fixture_pose_arrays
        from hoop_vision.app.view import fixture_match_result
        from hoop_vision.data.records import save_shot

        pose = fixture_pose_arrays()
        record = save_shot(
            "cue-shot",
            pose["keypoints_3d"],
            pose["keypoints_2d"],
            pose["scores"],
            pose["timestamps"],
            source_type=kwargs.get("source_type", "phone"),
            fps=30.0,
            processed_root=kwargs["processed_root"],
            catalog_path=kwargs["catalog_path"],
        )
        from hoop_vision.app.pipeline import UploadResult
        from hoop_vision.app.view import overlay_frames, placeholder_match_frames

        match = fixture_match_result()
        joints = pose["keypoints_2d"]
        return UploadResult(
            record=record,
            match=match,
            user_frames=overlay_frames(joints, pose["scores"]),
            match_frames=placeholder_match_frames(len(joints)),
            quality_flags=(),
            labels={},
            phases={},
            match_pose_placeholder=True,
        )

    monkeypatch.setattr("hoop_vision.api.jobs.process_upload", fake_process_upload)

    response = api_client.post(
        "/uploads",
        files={"file": ("clip.mp4", b"bytes", "video/mp4")},
        data={
            "click_x": "12.5",
            "click_y": "34.0",
            "click_frame": "2",
            "jersey_number": "23",
            "team_color": "away",
        },
    )
    assert response.status_code == 202
    import time

    job_id = response.json()["job_id"]
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        status = api_client.get(f"/uploads/{job_id}").json()
        if status["status"] in {"succeeded", "failed"}:
            break
        time.sleep(0.05)
    assert status["status"] == "succeeded"
    assert captured["click_xy"] == (12.5, 34.0)
    assert captured["click_frame"] == 2
    assert captured["jersey_number"] == 23
    assert captured["team_color"] == "away"


def test_extract_clip_pose_forwards_cues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from hoop_vision.pose.clip import extract_clip_pose

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"clip")
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    seen: dict[str, object] = {}

    monkeypatch.setattr(
        "hoop_vision.pose.clip.probe_video",
        lambda _path: (1, 24.0),
    )
    monkeypatch.setattr(
        "hoop_vision.pose.clip.iter_video_frames",
        lambda _path: (iter([frame]), 24.0),
    )

    def fake_lock(*_args, **kwargs):  # type: ignore[no-untyped-def]
        from hoop_vision.ingest.clip_lock import ClipLockResult, ShooterLockSnapshot
        from hoop_vision.ingest.phone import PersonBox

        seen.update(kwargs)
        box = PersonBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0)
        snapshot = ShooterLockSnapshot(
            shooter_boxes=[box],
            track_ids=[1],
            source_type="phone",
            jersey_number=kwargs.get("jersey_number"),
        )
        return ClipLockResult(crop_boxes=[box], snapshot=snapshot)

    monkeypatch.setattr("hoop_vision.pose.clip.lock_clip", fake_lock)
    monkeypatch.setattr("hoop_vision.pose.clip.load_rtmw3d", lambda: object())
    monkeypatch.setattr(
        "hoop_vision.pose.clip.estimate_crop_pose",
        lambda _model, _crop: (
            np.zeros((17, 3), dtype=np.float32),
            np.zeros((17, 2), dtype=np.float32),
            np.full(17, 0.9, dtype=np.float32),
        ),
    )
    monkeypatch.setattr(
        "hoop_vision.pose.clip.extract_pose_in_roi",
        lambda _frames, boxes, _est: (
            np.zeros((len(boxes), 17, 3), dtype=np.float32),
            np.zeros((len(boxes), 17, 2), dtype=np.float32),
            np.full((len(boxes), 17), 0.9, dtype=np.float32),
        ),
    )

    _pose, fps, _flags, snapshot = extract_clip_pose(
        video_path,
        "phone",
        click_xy=(1.0, 2.0),
        click_frame=1,
        jersey_number=7,
        team_color="#112233",
    )
    assert fps == 24.0
    assert seen["click_xy"] == (1.0, 2.0)
    assert seen["click_frame"] == 1
    assert seen["jersey_number"] == 7
    assert seen["team_color"] == "#112233"
    assert snapshot is not None
    assert snapshot.jersey_number == 7
