"""FastAPI service: health, uploads, catalog, library, and fixture mode."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from hoop_vision.app.pipeline import process_upload
from hoop_vision.app.view import UNSCORABLE_WARNING


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Temp HOOP_DATA_ROOT with fixture mode enabled."""
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def client(data_root: Path) -> TestClient:
    """Test client bound to the temp data root."""
    from hoop_vision.api import create_app

    return TestClient(create_app())


def test_health_returns_ok(client: TestClient) -> None:
    """GET /health returns plain text ok."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.text == "ok"


def test_status_fixture_mode(client: TestClient) -> None:
    """GET /status reports fixture mode without requiring weights."""
    response = client.get("/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["fixture"] is True
    assert payload["device"] == "cpu"
    assert payload["data_root"]
    assert payload["pipeline_version"]
    assert payload["schema_version"] == 1
    assert "models" in payload
    assert "library" in payload


def _poll_upload(client: TestClient, job_id: str, *, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        response = client.get(f"/uploads/{job_id}")
        assert response.status_code == 200
        body = response.json()
        if body["status"] in {"succeeded", "failed"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"upload job {job_id} did not finish")


def test_fixture_upload_pipeline(client: TestClient, data_root: Path) -> None:
    """Fixture upload completes with curry/booker match, warning, and pose arrays."""
    response = client.post(
        "/uploads",
        files={"file": ("clip.mp4", b"fixture-bytes", "video/mp4")},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert response.json()["status"] == "queued"

    finished = _poll_upload(client, job_id)
    assert finished["status"] == "succeeded"
    result = finished["result"]
    assert result is not None
    assert result["shot_id"]
    assert result["run_id"]
    assert result["match"]["base_player_id"] == "curry"
    assert result["match"]["upper_player_id"] == "booker"
    assert result["match"]["base_distance"] is not None
    assert result["match"]["upper_distance"] is not None
    deltas = result["match"]["deltas"]
    assert isinstance(deltas["coaching"], list)
    assert len(deltas["coaching"]) > 0
    assert result["warning"] == UNSCORABLE_WARNING
    assert result["quality_flags"]
    assert result["labels"]
    assert result["match_pose_placeholder"] is False
    assert result["fps"] > 0
    assert len(result["keypoints_2d"]) > 0
    assert len(result["scores"]) > 0
    assert len(result["timestamps"]) > 0
    match_keypoints = result["match_keypoints_2d"]
    assert match_keypoints is not None
    assert match_keypoints != result["keypoints_2d"]
    assert result["match_scores"] is not None
    assert len(result["keypoints_2d"]) == len(match_keypoints)
    assert result["match_pose_player_id"] == "booker"
    assert isinstance(result["phases"], dict)


def test_reprocess_creates_new_run_id(client: TestClient) -> None:
    """Uploading the same fixture clip again yields a different run_id."""
    files = {"file": ("same-clip.mp4", b"fixture-bytes", "video/mp4")}
    first = client.post("/uploads", files=files)
    assert first.status_code == 202
    first_body = _poll_upload(client, first.json()["job_id"])
    assert first_body["status"] == "succeeded"

    second = client.post("/uploads", files=files)
    assert second.status_code == 202
    second_body = _poll_upload(client, second.json()["job_id"])
    assert second_body["status"] == "succeeded"
    assert first_body["result"]["shot_id"] == second_body["result"]["shot_id"]
    assert first_body["result"]["run_id"] != second_body["result"]["run_id"]


def test_list_shots_filters_by_quality_flag(client: TestClient) -> None:
    """GET /shots?quality_flag= keeps rows containing that flag."""
    upload = client.post(
        "/uploads",
        files={"file": ("flagged.mp4", b"fixture-bytes", "video/mp4")},
    )
    finished = _poll_upload(client, upload.json()["job_id"])
    assert finished["status"] == "succeeded"
    shot_id = finished["result"]["shot_id"]
    flags = finished["result"]["quality_flags"]
    assert flags

    match = client.get("/shots", params={"quality_flag": flags[0]})
    assert match.status_code == 200
    matched_ids = {row["shot_id"] for row in match.json()["shots"]}
    assert shot_id in matched_ids

    miss = client.get("/shots", params={"quality_flag": "flag_never_present"})
    assert miss.status_code == 200
    assert shot_id not in {row["shot_id"] for row in miss.json()["shots"]}


def test_list_shots_includes_fixture_upload(client: TestClient) -> None:
    """GET /shots lists a completed fixture upload."""
    upload = client.post(
        "/uploads",
        files={"file": ("listed.mp4", b"fixture-bytes", "video/mp4")},
    )
    finished = _poll_upload(client, upload.json()["job_id"])
    shot_id = finished["result"]["shot_id"]

    listed = client.get("/shots")
    assert listed.status_code == 200
    shots = listed.json()["shots"]
    ids = {row["shot_id"] for row in shots}
    assert shot_id in ids
    row = next(item for item in shots if item["shot_id"] == shot_id)
    assert "record_dir" not in row
    assert row["run_id"] == finished["result"]["run_id"]


def test_library_missing_returns_empty(client: TestClient) -> None:
    """GET /library without library.json returns missing flag."""
    response = client.get("/library")
    assert response.status_code == 200
    assert response.json() == {"players": [], "missing": True}


def test_library_lists_players(data_root: Path, client: TestClient) -> None:
    """GET /library reads player ids from library.json."""
    library_dir = data_root / "library"
    library_dir.mkdir(parents=True)
    index = {
        "players": [
            {
                "player_id": "curry",
                "player_name": "Stephen Curry",
                "base_features": {"hip_drop": 0.1},
                "upper_features": {"release_angle": 45.0},
            }
        ]
    }
    (library_dir / "library.json").write_text(json.dumps(index), encoding="utf-8")

    response = client.get("/library")
    assert response.status_code == 200
    body = response.json()
    assert body["missing"] is False
    assert body["players"] == [{"player_id": "curry", "player_name": "Stephen Curry"}]


def test_shot_detail_returns_fixture_match(client: TestClient) -> None:
    """GET /shots/{shot_id}/{run_id} returns curry/booker match from shot.json."""
    upload = client.post(
        "/uploads",
        files={"file": ("detail.mp4", b"fixture-bytes", "video/mp4")},
    )
    assert upload.status_code == 202
    finished = _poll_upload(client, upload.json()["job_id"])
    assert finished["status"] == "succeeded"
    shot_id = finished["result"]["shot_id"]
    run_id = finished["result"]["run_id"]

    detail = client.get(f"/shots/{shot_id}/{run_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["match"]["base_player_id"] == "curry"
    assert body["match"]["upper_player_id"] == "booker"
    assert body["match"]["base_distance"] is not None
    assert body["match"]["upper_distance"] is not None


def _tiny_preview_mp4(tmp_path: Path) -> bytes:
    import cv2
    import numpy as np

    video_path = tmp_path / "frame0.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (64, 64),
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[:, :] = (30, 60, 90)
    writer.write(frame)
    writer.release()
    return video_path.read_bytes()


def test_preview_upload_returns_jpeg(client: TestClient, tmp_path: Path) -> None:
    """POST /preview returns a JPEG for a readable uploaded clip."""
    response = client.post(
        "/preview",
        files={"file": ("frame0.mp4", _tiny_preview_mp4(tmp_path), "video/mp4")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers.get("x-frame-count") == "1"
    assert float(response.headers.get("x-fps") or "0") == 30.0
    assert len(response.content) > 50


def _fail_if_read_video_frames(monkeypatch: pytest.MonkeyPatch, *modules: object) -> None:
    def fail_read(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("production path must not call read_video_frames")

    monkeypatch.setattr("hoop_vision.pose.extract.read_video_frames", fail_read)
    for module in modules:
        if hasattr(module, "read_video_frames"):
            monkeypatch.setattr(module, "read_video_frames", fail_read)


def test_library_timing_returns_fps_and_frame_count(client: TestClient, tmp_path: Path) -> None:
    """POST /library/timing returns fps and frame count for a short highlight."""
    response = client.post(
        "/library/timing",
        files={"file": ("highlight.mp4", _tiny_preview_mp4(tmp_path), "video/mp4")},
    )
    assert response.status_code == 200
    assert response.json() == {"fps": 30.0, "frame_count": 1}


def test_library_timing_streams_without_storing_frames(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /library/timing counts frames without storing a decoded frame list."""
    import hoop_vision.api.library_propose as library_propose_mod

    _fail_if_read_video_frames(monkeypatch, library_propose_mod)
    response = client.post(
        "/library/timing",
        files={"file": ("highlight.mp4", _tiny_preview_mp4(tmp_path), "video/mp4")},
    )
    assert response.status_code == 200
    assert response.json() == {"fps": 30.0, "frame_count": 1}


def test_preview_streams_without_storing_frames(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /preview returns a JPEG without storing a decoded frame list."""
    import hoop_vision.api.preview as preview_mod

    _fail_if_read_video_frames(monkeypatch, preview_mod)
    response = client.post(
        "/preview",
        files={"file": ("frame0.mp4", _tiny_preview_mp4(tmp_path), "video/mp4")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers.get("x-frame-count") == "1"


def test_library_timing_rejects_source_longer_than_forty_minutes(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /library/timing rejects a Library source longer than 40 minutes."""
    from hoop_vision.library.split import MAX_SOURCE_SECONDS
    from hoop_vision.pose.extract import source_duration_limit_message

    overlong_count = int(MAX_SOURCE_SECONDS * 30.0) + 1
    overlong_message = source_duration_limit_message(MAX_SOURCE_SECONDS)

    def fake_probe(_path: Path, *, max_seconds: float | None = None) -> tuple[int, float]:
        fps = 30.0
        if max_seconds is not None and (overlong_count / fps) > max_seconds:
            raise ValueError(overlong_message)
        return overlong_count, fps

    monkeypatch.setattr("hoop_vision.api.library_propose.inspect_video_timing", fake_probe)
    response = client.post(
        "/library/timing",
        files={"file": ("highlight.mp4", _tiny_preview_mp4(tmp_path), "video/mp4")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == overlong_message


def test_preview_allows_source_longer_than_forty_minutes(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Creator POST /preview stays uncapped when a clip is longer than 40 minutes."""
    import numpy as np

    from hoop_vision.library.split import MAX_SOURCE_SECONDS

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    overlong_count = int(MAX_SOURCE_SECONDS * 30.0) + 1

    def fake_iter(_path: Path) -> tuple[object, float]:
        def frames() -> object:
            for _ in range(overlong_count):
                yield frame

        return frames(), 30.0

    monkeypatch.setattr("hoop_vision.api.preview.iter_video_frames", fake_iter)
    response = client.post(
        "/preview",
        files={"file": ("creator.mp4", _tiny_preview_mp4(tmp_path), "video/mp4")},
    )
    assert response.status_code == 200
    assert response.headers.get("x-frame-count") == str(overlong_count)


def test_concurrent_upload_returns_409(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second upload while one is running returns 409."""
    started = threading.Event()
    release = threading.Event()

    def slow_upload(*args, **kwargs):  # type: ignore[no-untyped-def]
        started.set()
        release.wait(timeout=5.0)
        return process_upload(*args, **kwargs)

    monkeypatch.setattr("hoop_vision.api.jobs.process_upload", slow_upload)

    files = {"file": ("slow.mp4", b"fixture-bytes", "video/mp4")}
    first = client.post("/uploads", files=files)
    assert first.status_code == 202
    assert started.wait(timeout=5.0)

    second = client.post("/uploads", files=files)
    assert second.status_code == 409

    release.set()
    finished = _poll_upload(client, first.json()["job_id"])
    assert finished["status"] == "succeeded"
