"""FastAPI library ingest routes, fixture ingest, and the shared work slot."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from httpx import Response
from starlette.testclient import TestClient

from hoop_vision.api import create_app
from hoop_vision.app.pipeline import process_upload
from hoop_vision.data.records import load_shot
from hoop_vision.library.sidecar import load_inbox_sidecar
from hoop_vision.library.upload import (
    LibraryUploadClip,
    LibraryUploadRequest,
    LibraryUploadResult,
    ingest_library_upload,
    write_library_inbox_clips,
)
from hoop_vision.match.build import LibraryClip

_FORM = {
    "player_id": "tatum",
    "player_name": "Jayson Tatum",
    "source_type": "phone",
    "shooting_side": "right",
    "source_url": "https://example.invalid/tatum-01",
}
_CLIP = ("shot1.mp4", b"clip-bytes")
_INGEST = "hoop_vision.api.library_ingest.ingest_library_upload"


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Temp HOOP_DATA_ROOT with fixture mode enabled and temp ingest reports."""
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(
        "hoop_vision.library.ingest.DEFAULT_REPORT_ROOT", tmp_path / "library_ingest"
    )
    return tmp_path


@pytest.fixture
def client(data_root: Path) -> TestClient:
    """Test client bound to the temp data root."""
    return TestClient(create_app())


def _post_ingest(
    client: TestClient,
    videos: Sequence[tuple[str, bytes]] = (_CLIP,),
    **overrides: str | None,
) -> Response:
    form = {**_FORM, "clips": json.dumps([{} for _ in videos])}
    for key, value in overrides.items():
        if value is None:
            form.pop(key, None)
        else:
            form[key] = value
    files = [("files", (name, body, "video/mp4")) for name, body in videos]
    return client.post("/library/ingest", data=form, files=files)


def _post_upload(client: TestClient) -> Response:
    return client.post("/uploads", files={"file": ("creator.mp4", b"fixture", "video/mp4")})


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


def _finish_ingest(client: TestClient, response: Response) -> dict:
    assert response.status_code == 202
    return _poll(client, f"/library/ingest/{response.json()['job_id']}")


def _write_library(data_root: Path, player_id: str) -> None:
    library_dir = data_root / "library"
    library_dir.mkdir(parents=True, exist_ok=True)
    player = {
        "player_id": player_id,
        "player_name": player_id.title(),
        "base_features": {"hip_drop": 0.1},
        "upper_features": {"release_angle": 45.0},
    }
    (library_dir / "library.json").write_text(json.dumps({"players": [player]}), encoding="utf-8")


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


def test_fixture_ingest_rebuilds_library(client: TestClient, data_root: Path) -> None:
    """Fixture ingest writes the inbox and replaces library.json from the ledger."""
    _write_library(data_root, "curry")

    response = _post_ingest(client)
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    job_id = response.json()["job_id"]
    finished = _poll(client, f"/library/ingest/{job_id}")

    assert set(finished) == {"job_id", "status", "stage", "error", "result"}
    assert finished["job_id"] == job_id
    assert finished["status"] == "succeeded"
    assert finished["stage"] == "done"
    assert finished["error"] is None
    result = finished["result"]
    assert (result["accepted"], result["rejected"], result["skipped"], result["failed"]) == (
        1,
        0,
        0,
        0,
    )
    (clip,) = result["clips"]
    assert set(clip) == {"player_id", "clip_stem", "status", "shot_id", "run_id", "reason"}
    assert clip["player_id"] == "tatum"
    assert clip["clip_stem"] == "shot1"
    assert clip["status"] == "accepted"
    assert clip["shot_id"] == "tatum-shot1"
    assert result["uploaded_statuses"] == ["accepted"]
    expected_players = [{"player_id": "tatum", "player_name": "Jayson Tatum"}]
    assert result["players"] == expected_players
    assert result["library_written"] is True
    assert client.get("/library").json()["players"] == expected_players

    inbox_clip = data_root / "inbox" / "tatum" / "shot1.mp4"
    assert inbox_clip.read_bytes() == b"clip-bytes"
    sidecar = load_inbox_sidecar(inbox_clip.with_suffix(".json"), folder_player_id="tatum")
    written = json.loads(inbox_clip.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar.player_name == "Jayson Tatum"
    assert "license" not in written
    record = load_shot(
        clip["shot_id"],
        clip["run_id"],
        processed_root=data_root / "processed",
        catalog_path=data_root / "catalog" / "shots.sqlite",
    )
    assert record.meta.labels["player_id"] == "tatum"
    assert record.shot.base_features
    assert record.shot.upper_features


def test_two_clips_with_cues_are_accepted(client: TestClient, data_root: Path) -> None:
    """Each file pairs with its cue entry and both clips are accepted."""
    cues = [{"click_x": 10, "click_y": 20, "click_frame": 3}, {"jersey_number": 0}]
    response = _post_ingest(
        client,
        [("one.mp4", b"one"), ("two.mp4", b"two")],
        clips=json.dumps(cues),
        source_url=None,
        provenance="club practice",
        shooting_side="left",
    )
    finished = _finish_ingest(client, response)

    assert finished["status"] == "succeeded"
    assert finished["result"]["accepted"] == 2
    player_dir = data_root / "inbox" / "tatum"
    first = load_inbox_sidecar(player_dir / "one.json", folder_player_id="tatum")
    second = load_inbox_sidecar(player_dir / "two.json", folder_player_id="tatum")
    assert first.lock_cues.click_xy == (10.0, 20.0)
    assert first.lock_cues.click_frame == 3
    assert second.lock_cues.jersey_number == 0
    assert second.provenance == "club practice"


def test_fixture_ingest_only_processes_uploaded_clips(client: TestClient, data_root: Path) -> None:
    """Fixture ingest leaves unrelated pending inbox clips alone."""
    write_library_inbox_clips(
        LibraryUploadRequest(**_FORM, clips=(LibraryUploadClip("pending.mp4", b"pending"),))
    )

    finished = _finish_ingest(client, _post_ingest(client))

    assert finished["status"] == "succeeded"
    assert [clip["clip_stem"] for clip in finished["result"]["clips"]] == ["shot1"]
    assert not (data_root / "processed" / "tatum-pending").exists()


@pytest.mark.parametrize(
    ("videos", "overrides"),
    [
        ((_CLIP,), {"clips": "[]"}),
        ((("shot1.mov", b"clip"),), {}),
        ((_CLIP,), {"clips": "not json"}),
        ((_CLIP,), {"clips": "{}"}),
        ((_CLIP,), {"clips": "[1]"}),
        ((_CLIP,), {"clips": '[{"click_x": 1}]'}),
        ((_CLIP,), {"clips": None}),
        ((_CLIP,), {"player_id": "../x"}),
        ((_CLIP,), {"source_url": None}),
        ((("shot1.mp4", b""),), {}),
        ((), {}),
    ],
)
def test_invalid_ingest_returns_400(
    client: TestClient,
    data_root: Path,
    videos: tuple[tuple[str, bytes], ...],
    overrides: dict[str, str | None],
) -> None:
    """Invalid uploads are rejected before any inbox write or job."""
    response = _post_ingest(client, videos, **overrides)

    assert response.status_code == 400
    assert not (data_root / "inbox").exists()


def test_ingest_without_license_is_accepted(client: TestClient, data_root: Path) -> None:
    """POST /library/ingest no longer requires license."""
    finished = _finish_ingest(client, _post_ingest(client, license=None))

    assert finished["status"] == "succeeded"
    sidecar_path = data_root / "inbox" / "tatum" / "shot1.json"
    assert "license" not in json.loads(sidecar_path.read_text(encoding="utf-8"))


def test_omitted_player_id_is_derived_from_name(client: TestClient, data_root: Path) -> None:
    """A missing player_id is derived from player_name."""
    finished = _finish_ingest(client, _post_ingest(client, player_id=None))

    assert finished["status"] == "succeeded"
    (clip,) = finished["result"]["clips"]
    assert clip["player_id"] == "jayson-tatum"
    sidecar = load_inbox_sidecar(
        data_root / "inbox" / "jayson-tatum" / "shot1.json",
        folder_player_id="jayson-tatum",
    )
    assert sidecar.player_id == "jayson-tatum"


def test_blank_player_id_is_derived_from_name(client: TestClient, data_root: Path) -> None:
    """A blank player_id is derived from player_name."""
    finished = _finish_ingest(client, _post_ingest(client, player_id=""))

    assert finished["status"] == "succeeded"
    assert finished["result"]["clips"][0]["player_id"] == "jayson-tatum"


def test_omitted_player_id_reuses_library_name_match(client: TestClient, data_root: Path) -> None:
    """A missing player_id reuses the library id when the name matches."""
    library_dir = data_root / "library"
    library_dir.mkdir(parents=True, exist_ok=True)
    player = {
        "player_id": "tatum",
        "player_name": "Jayson Tatum",
        "base_features": {"hip_drop": 0.1},
        "upper_features": {"release_angle": 45.0},
    }
    (library_dir / "library.json").write_text(json.dumps({"players": [player]}), encoding="utf-8")

    finished = _finish_ingest(client, _post_ingest(client, player_id=None))

    assert finished["status"] == "succeeded"
    assert finished["result"]["clips"][0]["player_id"] == "tatum"


def test_unknown_ingest_job_returns_404(client: TestClient) -> None:
    """An unknown ingest job id is not found."""
    assert client.get("/library/ingest/missing").status_code == 404


def test_ingest_and_upload_job_ids_are_separate(client: TestClient) -> None:
    """Ingest and Creator jobs are only visible on their own routes."""
    ingest = _finish_ingest(client, _post_ingest(client))
    assert client.get(f"/uploads/{ingest['job_id']}").status_code == 404

    upload = _post_upload(client)
    assert upload.status_code == 202
    upload_id = upload.json()["job_id"]
    assert client.get(f"/library/ingest/{upload_id}").status_code == 404
    _poll(client, f"/uploads/{upload_id}")


def test_ingest_conflicts_with_running_upload(
    client: TestClient, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Library ingest returns 409 while a Creator upload holds the work slot."""
    held, started, release = _held(process_upload)
    monkeypatch.setattr("hoop_vision.api.jobs.process_upload", held)

    upload = _post_upload(client)
    assert upload.status_code == 202
    assert started.wait(timeout=5.0)
    assert _post_ingest(client).status_code == 409
    assert not (data_root / "inbox").exists()

    release.set()
    assert _poll(client, f"/uploads/{upload.json()['job_id']}")["status"] == "succeeded"


def test_upload_conflicts_with_running_ingest(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Creator upload and a second ingest return 409 while ingest holds the slot."""
    held, started, release = _held(ingest_library_upload)
    monkeypatch.setattr(_INGEST, held)

    ingest = _post_ingest(client)
    assert ingest.status_code == 202
    assert started.wait(timeout=5.0)
    running = client.get(f"/library/ingest/{ingest.json()['job_id']}").json()
    assert running["status"] == "running"
    assert running["stage"] == "ingest"
    assert _post_upload(client).status_code == 409
    assert _post_ingest(client).status_code == 409

    release.set()
    assert _finish_ingest(client, ingest)["status"] == "succeeded"


def test_ingest_routes_precede_player_route(client: TestClient, data_root: Path) -> None:
    """Ingest routes are registered first, and player `ingest` stays a normal player."""
    paths = [getattr(route, "path", "") for route in client.app.routes]
    player_index = paths.index("/library/{player_id}")
    assert paths.index("/library/ingest") < player_index
    assert paths.index("/library/ingest/{job_id}") < player_index

    _write_library(data_root, "ingest")
    assert client.get("/library/ingest").json()["player_id"] == "ingest"
    assert _finish_ingest(client, _post_ingest(client))["status"] == "succeeded"


def test_ingest_crash_fails_job_and_frees_slot(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception from ingest marks the job failed and releases the work slot."""

    def crash(request: LibraryUploadRequest, **kwargs: object) -> LibraryUploadResult:
        raise RuntimeError("ledger unreadable")

    monkeypatch.setattr(_INGEST, crash)
    failed = _finish_ingest(client, _post_ingest(client))
    assert failed["status"] == "failed"
    assert failed["error"] == "ledger unreadable"
    assert failed["result"] is None

    monkeypatch.setattr(_INGEST, ingest_library_upload)
    assert _finish_ingest(client, _post_ingest(client))["status"] == "succeeded"


def test_live_ingest_uses_default_processor_and_reports_clip_failures(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live mode leaves process_clip unset; clip failures still succeed the job."""
    monkeypatch.delenv("HOOP_UI_FIXTURE")
    seen: list[object] = []

    def broken_clip(clip: LibraryClip, video_path: Path) -> object:
        raise RuntimeError("no shooter")

    def fake_live(request: LibraryUploadRequest, **kwargs: object) -> LibraryUploadResult:
        seen.append(kwargs["process_clip"])
        kwargs["process_clip"] = broken_clip
        return ingest_library_upload(request, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(_INGEST, fake_live)
    write_library_inbox_clips(
        LibraryUploadRequest(**_FORM, clips=(LibraryUploadClip("pending.mp4", b"pending"),))
    )
    finished = _finish_ingest(client, _post_ingest(client))

    assert seen == [None]
    assert finished["status"] == "succeeded"
    result = finished["result"]
    assert result["failed"] == 2
    assert result["uploaded_statuses"] == ["failed"]
    assert result["clips"][0]["reason"] == "no shooter"
    assert result["players"] == []
    assert result["library_written"] is False


def _source_mp4_bytes(tmp_path: Path, frame_count: int = 20) -> bytes:
    video_path = tmp_path / "highlight.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (64, 64),
    )
    for index in range(frame_count):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[:, :] = (index * 8, 50, 90)
        writer.write(frame)
    writer.release()
    return video_path.read_bytes()


def _post_range_ingest(
    client: TestClient,
    video: bytes,
    ranges: list[dict[str, object]],
    filename: str = "highlight.mp4",
    extra_files: Sequence[tuple[str, bytes]] = (),
    **overrides: str | None,
) -> Response:
    form = {key: value for key, value in _FORM.items() if key != "player_id"}
    form["player_id"] = _FORM["player_id"]
    form["ranges"] = json.dumps(ranges)
    for key, value in overrides.items():
        if value is None:
            form.pop(key, None)
        else:
            form[key] = value
    files = [("files", (filename, video, "video/mp4"))]
    files.extend(("files", (name, body, "video/mp4")) for name, body in extra_files)
    return client.post("/library/ingest", data=form, files=files)


def test_range_ingest_writes_one_inbox_pair_per_range(
    client: TestClient, data_root: Path, tmp_path: Path
) -> None:
    """Range ingest cuts the source once per range and writes inbox pairs."""
    video = _source_mp4_bytes(tmp_path, frame_count=20)
    finished = _finish_ingest(
        client,
        _post_range_ingest(
            client,
            video,
            [
                {"start_frame": 2, "end_frame": 8, "click_x": 10, "click_y": 20, "click_frame": 5},
                {"start_frame": 10, "end_frame": 16},
            ],
        ),
    )

    assert finished["status"] == "succeeded"
    assert finished["result"]["accepted"] == 2
    player_dir = data_root / "inbox" / "tatum"
    first = load_inbox_sidecar(player_dir / "highlight-1.json", folder_player_id="tatum")
    second = load_inbox_sidecar(player_dir / "highlight-2.json", folder_player_id="tatum")
    assert (player_dir / "highlight-1.mp4").is_file()
    assert (player_dir / "highlight-2.mp4").is_file()
    assert first.lock_cues.click_xy == (10.0, 20.0)
    assert first.lock_cues.click_frame == 3
    assert second.lock_cues.click_xy is None
    written = json.loads((player_dir / "highlight-1.json").read_text(encoding="utf-8"))
    assert "license" not in written


def test_range_ingest_derives_player_id_from_name(
    client: TestClient, data_root: Path, tmp_path: Path
) -> None:
    """Range ingest still derives player_id from player_name when omitted."""
    video = _source_mp4_bytes(tmp_path, frame_count=12)
    finished = _finish_ingest(
        client,
        _post_range_ingest(
            client,
            video,
            [{"start_frame": 0, "end_frame": 5}],
            player_id=None,
        ),
    )

    assert finished["status"] == "succeeded"
    assert finished["result"]["clips"][0]["player_id"] == "jayson-tatum"
    sidecar = load_inbox_sidecar(
        data_root / "inbox" / "jayson-tatum" / "highlight-1.json",
        folder_player_id="jayson-tatum",
    )
    assert sidecar.player_id == "jayson-tatum"


def test_empty_ranges_returns_400(client: TestClient, data_root: Path, tmp_path: Path) -> None:
    """An empty ranges array is rejected before any inbox write."""
    response = _post_range_ingest(client, _source_mp4_bytes(tmp_path), [])

    assert response.status_code == 400
    assert not (data_root / "inbox").exists()


def test_ranges_with_multiple_files_returns_400(
    client: TestClient, data_root: Path, tmp_path: Path
) -> None:
    """Range ingest requires exactly one source file."""
    video = _source_mp4_bytes(tmp_path)
    response = _post_range_ingest(
        client,
        video,
        [{"start_frame": 0, "end_frame": 4}],
        extra_files=(("other.mp4", video),),
    )

    assert response.status_code == 400
    assert not (data_root / "inbox").exists()


def test_range_ingest_busy_slot_returns_409_without_cutting(
    client: TestClient, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy work slot returns 409 before any range decode or OpenCV cut."""
    held, started, release = _held(process_upload)
    monkeypatch.setattr("hoop_vision.api.jobs.process_upload", held)

    def fail_if_cut(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("range ingest must not cut before taking the work slot")

    monkeypatch.setattr("hoop_vision.library.upload.clips_from_source_ranges", fail_if_cut)

    upload = _post_upload(client)
    assert upload.status_code == 202
    assert started.wait(timeout=5.0)
    response = _post_range_ingest(
        client,
        b"not-a-video",
        [{"start_frame": 0, "end_frame": 4}],
    )
    assert response.status_code == 409
    assert not (data_root / "inbox").exists()

    release.set()
    assert _poll(client, f"/uploads/{upload.json()['job_id']}")["status"] == "succeeded"
