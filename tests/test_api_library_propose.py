"""FastAPI library propose-clips routes and the shared work slot."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from httpx import Response
from starlette.testclient import TestClient

from hoop_vision.api import create_app
from hoop_vision.api.library_propose import inspect_library_timing, inspect_propose_video
from hoop_vision.app.pipeline import process_upload

_FORM = {
    "source_type": "phone",
    "shooting_side": "right",
    "click_x": "12",
    "click_y": "20",
    "click_frame": "2",
    "scene_start": "0",
    "scene_end": "7",
}


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Temp HOOP_DATA_ROOT with fixture mode enabled."""
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def client(data_root: Path) -> TestClient:
    """Test client bound to the temp data root."""
    return TestClient(create_app())


def _tiny_mp4_bytes(tmp_path: Path, frame_count: int = 8) -> bytes:
    video_path = tmp_path / "highlight.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (64, 64),
    )
    for index in range(frame_count):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[:, :] = (index * 10, 40, 90)
        writer.write(frame)
    writer.release()
    return video_path.read_bytes()


def _post_propose(
    client: TestClient,
    video: bytes,
    filename: str = "highlight.mp4",
    **overrides: str | None,
) -> Response:
    form = dict(_FORM)
    for key, value in overrides.items():
        if value is None:
            form.pop(key, None)
        else:
            form[key] = value
    return client.post(
        "/library/propose-clips",
        data=form,
        files={"file": (filename, video, "video/mp4")},
    )


def _poll(client: TestClient, path: str, *, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        response = client.get(path)
        assert response.status_code == 200
        body = response.json()
        if body["status"] in {"succeeded", "failed"}:
            return body
        time.sleep(0.02)
    raise AssertionError(f"job at {path} did not finish")


def _held(
    func: Callable[..., object],
) -> tuple[Callable[..., object], threading.Event, threading.Event]:
    started = threading.Event()
    release = threading.Event()

    def held(*args: object, **kwargs: object) -> object:
        started.set()
        release.wait(timeout=5.0)
        return func(*args, **kwargs)

    return held, started, release


def test_fixture_propose_returns_whole_clip_range(client: TestClient, tmp_path: Path) -> None:
    """Fixture propose queues a job whose result covers the whole source clip."""
    video = _tiny_mp4_bytes(tmp_path, frame_count=8)
    response = _post_propose(client, video)

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    job_id = response.json()["job_id"]
    finished = _poll(client, f"/library/propose-clips/{job_id}")

    assert finished["job_id"] == job_id
    assert finished["status"] == "succeeded"
    assert finished["error"] is None
    result = finished["result"]
    assert result["frame_count"] == 8
    assert result["fps"] == 30.0
    assert result["ranges"] == [{"start_frame": 0, "end_frame": 7}]
    assert result["scene_start"] == 0
    keypoints = result["keypoints_2d"]
    scores = result["scores"]
    assert isinstance(keypoints, list)
    assert isinstance(scores, list)
    assert len(keypoints) == 8
    assert len(keypoints[0]) == 17
    assert len(keypoints[0][0]) == 2
    assert len(scores) == 8
    assert len(scores[0]) == 17
    assert all(
        isinstance(coord, (int, float)) and coord == coord
        for frame in keypoints
        for joint in frame
        for coord in joint
    )
    assert all(score >= 0.3 for frame in scores for score in frame)


def test_missing_click_returns_400(client: TestClient, tmp_path: Path) -> None:
    """Propose requires a click that selects the shooter."""
    video = _tiny_mp4_bytes(tmp_path)
    response = _post_propose(client, video, click_x=None, click_y=None)

    assert response.status_code == 400


def test_missing_scene_bounds_returns_400(client: TestClient, tmp_path: Path) -> None:
    """Propose requires inclusive scene_start and scene_end."""
    video = _tiny_mp4_bytes(tmp_path)
    response = _post_propose(client, video, scene_start=None, scene_end=None)

    assert response.status_code == 400
    assert "scene_start and scene_end are required" in response.json()["detail"]


def test_propose_conflicts_with_running_upload(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Propose returns 409 while a Creator upload holds the work slot."""
    held, started, release = _held(process_upload)
    monkeypatch.setattr("hoop_vision.api.jobs.process_upload", held)

    upload = client.post("/uploads", files={"file": ("creator.mp4", b"fixture", "video/mp4")})
    assert upload.status_code == 202
    assert started.wait(timeout=5.0)
    video = _tiny_mp4_bytes(tmp_path)
    assert _post_propose(client, video).status_code == 409

    release.set()
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        body = client.get(f"/uploads/{upload.json()['job_id']}").json()
        if body["status"] in {"succeeded", "failed"}:
            break
        time.sleep(0.02)
    else:
        raise AssertionError("upload did not finish")
    assert body["status"] == "succeeded"


def test_propose_routes_precede_player_route(client: TestClient) -> None:
    """Propose routes are registered before GET /library/{player_id}."""
    paths = [getattr(route, "path", "") for route in client.app.routes]
    player_index = paths.index("/library/{player_id}")
    assert paths.index("/library/propose-clips") < player_index
    assert paths.index("/library/propose-clips/{job_id}") < player_index
    assert paths.index("/library/scene-cuts") < player_index
    assert paths.index("/library/scene-cuts/{job_id}") < player_index
    assert client.get("/library/propose-clips").status_code != 404


def test_unknown_propose_job_returns_404(client: TestClient) -> None:
    """An unknown propose job id is not found."""
    assert client.get("/library/propose-clips/missing").status_code == 404


def _post_scene_cuts(client: TestClient, video: bytes, filename: str = "highlight.mp4") -> Response:
    return client.post(
        "/library/scene-cuts",
        files={"file": (filename, video, "video/mp4")},
    )


def test_fixture_scene_cuts_returns_whole_source_scene(client: TestClient, tmp_path: Path) -> None:
    """Fixture scene-cuts returns one scene spanning the whole clip."""
    video = _tiny_mp4_bytes(tmp_path, frame_count=8)
    response = _post_scene_cuts(client, video)
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    finished = _poll(client, f"/library/scene-cuts/{job_id}")
    assert finished["status"] == "succeeded"
    result = finished["result"]
    assert result["frame_count"] == 8
    assert result["scenes"] == [{"start_frame": 0, "end_frame": 7}]


def test_fixture_scene_cuts_returns_no_scenes_when_too_short(
    client: TestClient, tmp_path: Path
) -> None:
    """Fixture scene-cuts returns no scenes when the clip has fewer than 3 frames."""
    video = _tiny_mp4_bytes(tmp_path, frame_count=2)
    response = _post_scene_cuts(client, video)
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    finished = _poll(client, f"/library/scene-cuts/{job_id}")
    assert finished["status"] == "succeeded"
    result = finished["result"]
    assert result["frame_count"] == 2
    assert result["scenes"] == []


def test_click_outside_scene_returns_400(client: TestClient, tmp_path: Path) -> None:
    """Propose returns 400 when the click frame is outside the requested scene."""
    video = _tiny_mp4_bytes(tmp_path, frame_count=8)
    response = _post_propose(client, video, click_frame="2", scene_start="4", scene_end="7")
    assert response.status_code == 400


def test_scene_cuts_conflicts_with_running_upload(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scene-cuts returns 409 while a Creator upload holds the work slot."""
    held, started, release = _held(process_upload)
    monkeypatch.setattr("hoop_vision.api.jobs.process_upload", held)
    upload = client.post("/uploads", files={"file": ("creator.mp4", b"fixture", "video/mp4")})
    assert upload.status_code == 202
    assert started.wait(timeout=5.0)
    video = _tiny_mp4_bytes(tmp_path)
    assert _post_scene_cuts(client, video).status_code == 409
    release.set()
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        body = client.get(f"/uploads/{upload.json()['job_id']}").json()
        if body["status"] in {"succeeded", "failed"}:
            break
        time.sleep(0.02)
    else:
        raise AssertionError("upload did not finish")


def test_scene_cuts_routes_precede_player_route(client: TestClient) -> None:
    """Scene-cuts routes are registered before GET /library/{player_id}."""
    paths = [getattr(route, "path", "") for route in client.app.routes]
    player_index = paths.index("/library/{player_id}")
    assert paths.index("/library/scene-cuts") < player_index
    assert paths.index("/library/scene-cuts/{job_id}") < player_index
    assert client.get("/library/scene-cuts").status_code == 405


def test_unknown_scene_cuts_job_returns_404(client: TestClient) -> None:
    """An unknown scene-cuts job id is not found."""
    assert client.get("/library/scene-cuts/missing").status_code == 404


def test_inspect_library_timing_rejects_empty_unreadable_and_overlong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cheap Library timing rejects empty, unreadable, and over-40-minute clips."""
    from hoop_vision.library.split import MAX_SOURCE_SECONDS
    from hoop_vision.pose.extract import source_duration_limit_message

    with pytest.raises(ValueError, match="upload is empty"):
        inspect_library_timing(b"", "highlight.mp4")

    with pytest.raises(ValueError, match="video is unreadable"):
        inspect_library_timing(b"not-a-video", "highlight.mp4")

    video = _tiny_mp4_bytes(tmp_path, frame_count=8)
    monkeypatch.setattr("hoop_vision.library.split.MAX_SOURCE_SECONDS", 0.05)
    monkeypatch.setattr("hoop_vision.api.library_propose.MAX_SOURCE_SECONDS", 0.05)
    with pytest.raises(ValueError, match="source video is longer than 0.05 seconds"):
        inspect_library_timing(video, "highlight.mp4")

    overlong_count = int(MAX_SOURCE_SECONDS * 30.0) + 1
    overlong_message = source_duration_limit_message(MAX_SOURCE_SECONDS)

    def fake_timing(_path: Path, *, max_seconds: float | None = None) -> tuple[int, float]:
        fps = 30.0
        if max_seconds is not None and (overlong_count / fps) > max_seconds:
            raise ValueError(overlong_message)
        return overlong_count, fps

    monkeypatch.setattr("hoop_vision.library.split.MAX_SOURCE_SECONDS", MAX_SOURCE_SECONDS)
    monkeypatch.setattr("hoop_vision.api.library_propose.MAX_SOURCE_SECONDS", MAX_SOURCE_SECONDS)
    monkeypatch.setattr("hoop_vision.api.library_propose.inspect_video_timing", fake_timing)
    with pytest.raises(ValueError, match="source video is longer than 40 minutes"):
        inspect_library_timing(video, "highlight.mp4")


def test_inspect_library_timing_does_not_full_decode_when_metadata_is_trustworthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Library inspect uses cheap timing instead of a full-file probe."""
    video = _tiny_mp4_bytes(tmp_path, frame_count=8)

    def fail_probe(*_args: object, **_kwargs: object) -> tuple[int, float]:
        raise AssertionError("Library timing must not full-decode when metadata is trustworthy")

    monkeypatch.setattr("hoop_vision.pose.extract.probe_video", fail_probe)
    frame_count, fps = inspect_library_timing(video, "highlight.mp4")
    assert frame_count == 8
    assert fps == 30.0


def test_inspect_propose_video_falls_back_when_metadata_undercounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Find shots inspect uses the decoded count when the opened scene is past metadata."""
    video = _tiny_mp4_bytes(tmp_path, frame_count=8)

    def undercount(_path: Path, *, max_seconds: float | None = None) -> tuple[int, float]:
        return 4, 30.0

    monkeypatch.setattr("hoop_vision.api.library_propose.inspect_video_timing", undercount)
    frame_count, fps = inspect_propose_video(video, "highlight.mp4", 6, 4, 7)
    assert frame_count == 8
    assert fps == 30.0
