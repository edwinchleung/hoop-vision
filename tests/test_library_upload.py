"""Library upload helper: inbox writes, validation, and ingest handoff."""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from hoop_vision.data import load_shot, save_shot
from hoop_vision.data.schema import ShotRecord
from hoop_vision.library.ingest import InboxProcessClip, IngestReport
from hoop_vision.library.sidecar import load_inbox_sidecar
from hoop_vision.library.upload import (
    LibraryUploadClip,
    LibraryUploadError,
    LibraryUploadRequest,
    clips_from_source_ranges,
    ingest_library_upload,
    pair_library_upload_clips,
    write_library_inbox_clips,
)
from hoop_vision.match.build import LibraryClip
from hoop_vision.match.library import load_library
from hoop_vision.shot import analyze_shot, write_shot_features

JOINT_COUNT = 17
FRAME_COUNT = 20


def _jumpshot_joints() -> np.ndarray:
    joints = np.zeros((FRAME_COUNT, JOINT_COUNT, 2), dtype=np.float32)
    for t in range(FRAME_COUNT):
        joints[t, 5] = (40.0, 50.0)
        joints[t, 6] = (80.0, 50.0)
        joints[t, 8] = (85.0, 80.0)
        joints[t, 10] = (90.0, 95.0 - 3.0 * t)
        joints[t, 11] = (48.0, 100.0)
        joints[t, 12] = (72.0, 100.0)
        joints[t, 13] = (48.0 - (8.0 if t == 4 else 0.0), 140.0 + (10.0 if t == 4 else 0.0))
        joints[t, 14] = (72.0 + (8.0 if t == 4 else 0.0), 140.0 + (10.0 if t == 4 else 0.0))
        joints[t, 15] = (40.0, 180.0)
        joints[t, 16] = (80.0, 180.0)
        if t >= 10:
            joints[t, 10] = (90.0, 20.0)
    joints[10, 10] = (90.0, 28.0)
    return joints


def _accepting_processor(processed_root: Path, catalog_path: Path) -> InboxProcessClip:
    def process_clip(clip: LibraryClip, video_path: Path) -> ShotRecord:
        joints = _jumpshot_joints()
        keypoints_3d = np.zeros((FRAME_COUNT, JOINT_COUNT, 3), dtype=np.float32)
        keypoints_3d[:, :, :2] = joints
        record = save_shot(
            clip.shot_id,
            keypoints_3d,
            joints,
            np.full((FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32),
            np.arange(FRAME_COUNT, dtype=np.float32) / 30.0,
            source_type="phone",
            fps=30.0,
            player_name=clip.player_name,
            labels={"player_id": clip.player_id},
            processed_root=processed_root,
            catalog_path=catalog_path,
        )
        write_shot_features(record.record_dir, analyze_shot(record))
        return load_shot(
            clip.shot_id,
            record.meta.run_id,
            processed_root=processed_root,
            catalog_path=catalog_path,
        )

    return process_clip


def _clip(filename: str = "shot1.mp4", video_bytes: bytes = b"clip-bytes") -> LibraryUploadClip:
    return LibraryUploadClip(filename=filename, video_bytes=video_bytes)


def _request(*clips: LibraryUploadClip) -> LibraryUploadRequest:
    return LibraryUploadRequest(
        player_id="curry",
        player_name="Stephen Curry",
        source_type="phone",
        shooting_side="right",
        source_url="https://example.invalid/curry-01",
        clips=clips or (_clip(),),
    )


def _failing_processor(clip: LibraryClip, video_path: Path) -> ShotRecord:
    raise RuntimeError("no shooter")


def _ingest(
    tmp_path: Path,
    request: LibraryUploadRequest,
    process_clip: InboxProcessClip | None = None,
) -> IngestReport:
    processed_root = tmp_path / "processed"
    catalog_path = tmp_path / "catalog" / "shots.sqlite"
    upload = ingest_library_upload(
        request,
        inbox_root=tmp_path / "inbox",
        library_root=tmp_path / "library",
        processed_root=processed_root,
        catalog_path=catalog_path,
        report_root=tmp_path / "artifacts" / "library_ingest",
        process_clip=process_clip or _accepting_processor(processed_root, catalog_path),
    )
    return upload.report


def test_one_clip_writes_inbox_pair_and_ingests(tmp_path: Path) -> None:
    """One uploaded clip becomes an mp4 and loadable sidecar that ingest accepts."""
    report = _ingest(tmp_path, _request())

    player_dir = tmp_path / "inbox" / "curry"
    assert (player_dir / "shot1.mp4").read_bytes() == b"clip-bytes"
    sidecar = load_inbox_sidecar(player_dir / "shot1.json", folder_player_id="curry")
    assert sidecar.player_name == "Stephen Curry"
    written = json.loads((player_dir / "shot1.json").read_text(encoding="utf-8"))
    assert "license" not in written
    assert report.accepted == 1
    assert report.clips[0].shot_id == "curry-shot1"
    assert [player.player_id for player in load_library(tmp_path / "library")] == ["curry"]


def test_two_clips_both_write_and_ingest(tmp_path: Path) -> None:
    """A batch for one player writes and ingests every clip."""
    report = _ingest(tmp_path, _request(_clip("one.mp4", b"one"), _clip("two.mp4", b"two")))

    player_dir = tmp_path / "inbox" / "curry"
    for stem in ("one", "two"):
        assert (player_dir / f"{stem}.mp4").is_file()
        load_inbox_sidecar(player_dir / f"{stem}.json", folder_player_id="curry")
    assert report.accepted == 2
    assert {clip.shot_id for clip in report.clips} == {"curry-one", "curry-two"}


def test_write_returns_video_paths_in_clip_order(tmp_path: Path) -> None:
    """write_library_inbox_clips returns each written mp4 path."""
    paths = write_library_inbox_clips(_request(_clip("b.mp4"), _clip("a.mp4")), inbox_root=tmp_path)

    assert paths == (tmp_path / "curry" / "b.mp4", tmp_path / "curry" / "a.mp4")


def test_write_uses_default_inbox_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without an override, clips land in the resolved inbox root."""
    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))

    assert write_library_inbox_clips(_request()) == (tmp_path / "inbox" / "curry" / "shot1.mp4",)


@pytest.mark.parametrize("existing", ["shot1.mp4", "shot1.json", "SHOT1.MP4"])
def test_existing_stem_collision_uses_suffix(tmp_path: Path, existing: str) -> None:
    """A taken stem gets -2, and a repeat in the same batch gets -3."""
    player_dir = tmp_path / "curry"
    player_dir.mkdir()
    (player_dir / existing).write_bytes(b"existing")

    paths = write_library_inbox_clips(_request(_clip(), _clip()), inbox_root=tmp_path)

    assert [path.name for path in paths] == ["shot1-2.mp4", "shot1-3.mp4"]
    assert (player_dir / existing).read_bytes() == b"existing"


def test_retry_replaces_failed_inbox_pair(tmp_path: Path) -> None:
    """Resubmitting a failed clip rewrites the same inbox pair with the new cues."""
    assert _ingest(tmp_path, _request(), _failing_processor).failed == 1

    report = _ingest(tmp_path, _request(replace(_clip(), jersey_number=30)))

    player_dir = tmp_path / "inbox" / "curry"
    assert sorted(path.name for path in player_dir.iterdir()) == ["shot1.json", "shot1.mp4"]
    sidecar = load_inbox_sidecar(player_dir / "shot1.json", folder_player_id="curry")
    assert sidecar.lock_cues.jersey_number == 30
    assert report.accepted == 1
    assert report.clips[0].shot_id == "curry-shot1"


def test_retry_replaces_rejected_suffixed_pair(tmp_path: Path) -> None:
    """A rejected clip stored under a suffix is replaced without touching the accepted one."""
    _ingest(tmp_path, _request(_clip(video_bytes=b"first")))
    second = _clip(video_bytes=b"second")
    accept = _accepting_processor(tmp_path / "processed", tmp_path / "catalog" / "shots.sqlite")

    def reject(clip: LibraryClip, video_path: Path) -> ShotRecord:
        record = accept(clip, video_path)
        return replace(record, shot=replace(record.shot, base_features={}))

    assert _ingest(tmp_path, _request(second), reject).rejected == 1
    player_dir = tmp_path / "inbox" / "curry"

    paths = write_library_inbox_clips(
        _request(second, second),
        inbox_root=tmp_path / "inbox",
        library_root=tmp_path / "library",
    )

    assert [path.name for path in paths] == ["shot1-2.mp4", "shot1-3.mp4"]
    assert (player_dir / "shot1.mp4").read_bytes() == b"first"


def test_different_video_does_not_replace_failed_pair(tmp_path: Path) -> None:
    """A different video with the same stem still gets a suffix."""
    _ingest(tmp_path, _request(), _failing_processor)

    (path,) = write_library_inbox_clips(
        _request(_clip(video_bytes=b"other")),
        inbox_root=tmp_path / "inbox",
        library_root=tmp_path / "library",
    )

    assert path.name == "shot1-2.mp4"
    assert (tmp_path / "inbox" / "curry" / "shot1.mp4").read_bytes() == b"clip-bytes"


def test_clip_stem_is_sanitized(tmp_path: Path) -> None:
    """Directories are dropped and unsafe characters collapse to dashes."""
    (path,) = write_library_inbox_clips(
        _request(_clip("uploads/..My  shot!_v1.2-.MP4")), inbox_root=tmp_path
    )

    assert path == tmp_path / "curry" / "My-shot-_v1.2.mp4"
    assert path.with_suffix(".json").is_file()


def test_sidecar_includes_only_set_cues(tmp_path: Path) -> None:
    """Per-clip cues are written when set and omitted when unset."""
    cued = replace(
        _clip("cued.mp4"),
        click_x=12.5,
        click_y=40.0,
        click_frame=7,
        jersey_number=0,
        team_color="home",
    )
    plain_path, cued_path = write_library_inbox_clips(
        _request(_clip("plain.mp4"), cued), inbox_root=tmp_path
    )

    plain = json.loads(plain_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert set(plain) == {
        "player_id",
        "player_name",
        "source_type",
        "shooting_side",
        "source_url",
    }
    cues = load_inbox_sidecar(cued_path.with_suffix(".json"), folder_player_id="curry").lock_cues
    assert cues.click_xy == (12.5, 40.0)
    assert cues.click_frame == 7
    assert cues.jersey_number == 0
    assert cues.team_color == "home"


@pytest.mark.parametrize(
    ("clip", "message"),
    [
        (_clip("shot.mov"), "mp4"),
        (_clip(video_bytes=b""), "empty"),
        (_clip("!!!.mp4"), "stem"),
        (replace(_clip(), click_x=10.0), "click_x and click_y"),
        (replace(_clip(), jersey_number=100), "jersey_number"),
    ],
)
def test_invalid_clip_raises_without_writing(
    tmp_path: Path, clip: LibraryUploadClip, message: str
) -> None:
    """An invalid clip rejects the whole batch before any file is written."""
    with pytest.raises(LibraryUploadError, match=message):
        write_library_inbox_clips(_request(_clip("ok.mp4"), clip), inbox_root=tmp_path)

    assert not (tmp_path / "curry").exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("source_url", "", "source_url or provenance"),
        ("player_id", "../x", "player_id"),
        ("player_name", "", "player_name"),
    ],
)
def test_invalid_player_metadata_raises(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    """Invalid shared player metadata raises LibraryUploadError."""
    with pytest.raises(LibraryUploadError, match=message):
        write_library_inbox_clips(replace(_request(), **{field: value}), inbox_root=tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_omitted_player_id_is_derived_from_name(tmp_path: Path) -> None:
    """A blank player_id is slugged from player_name when the library is empty."""
    request = replace(_request(), player_id="")

    (path,) = write_library_inbox_clips(
        request, inbox_root=tmp_path / "inbox", library_root=tmp_path / "library"
    )

    assert path == tmp_path / "inbox" / "stephen-curry" / "shot1.mp4"
    sidecar = load_inbox_sidecar(path.with_suffix(".json"), folder_player_id="stephen-curry")
    assert sidecar.player_id == "stephen-curry"


def test_omitted_player_id_reuses_library_name_match(tmp_path: Path) -> None:
    """A blank player_id reuses the library id when the player name matches."""
    library_root = tmp_path / "library"
    library_root.mkdir()
    (library_root / "library.json").write_text(
        json.dumps(
            {
                "players": [
                    {
                        "player_id": "curry",
                        "player_name": "Stephen Curry",
                        "base_features": {"hip_drop": 0.1},
                        "upper_features": {"release_angle": 45.0},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    request = replace(_request(), player_id="")

    (path,) = write_library_inbox_clips(
        request, inbox_root=tmp_path / "inbox", library_root=library_root
    )

    assert path == tmp_path / "inbox" / "curry" / "shot1.mp4"


def test_explicit_player_id_is_kept(tmp_path: Path) -> None:
    """An explicit player_id is used even when it differs from the name slug."""
    (path,) = write_library_inbox_clips(_request(), inbox_root=tmp_path)

    assert path == tmp_path / "curry" / "shot1.mp4"


def test_empty_clips_raises(tmp_path: Path) -> None:
    """An upload needs at least one clip."""
    with pytest.raises(LibraryUploadError, match="clip"):
        write_library_inbox_clips(replace(_request(), clips=()), inbox_root=tmp_path)


def test_pair_clips_matches_videos_to_cues() -> None:
    """Videos and per-clip cues pair in order."""
    clips = pair_library_upload_clips(
        [("a.mp4", b"a"), ("b.mp4", b"b")],
        [{"click_x": 1, "click_y": 2, "click_frame": 3}, {"jersey_number": 30}],
    )

    assert clips == (
        LibraryUploadClip("a.mp4", b"a", click_x=1.0, click_y=2.0, click_frame=3),
        LibraryUploadClip("b.mp4", b"b", jersey_number=30),
    )


def test_pair_clips_rejects_length_mismatch() -> None:
    """Each video needs exactly one cue entry."""
    with pytest.raises(LibraryUploadError, match="clips"):
        pair_library_upload_clips([("a.mp4", b"a")], [])


def test_pair_clips_rejects_invalid_cues() -> None:
    """Invalid cue entries raise LibraryUploadError."""
    with pytest.raises(LibraryUploadError, match="click_x and click_y"):
        pair_library_upload_clips([("a.mp4", b"a")], [{"click_x": 1}])


def _source_mp4_bytes(frame_count: int = 8) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        video_path = Path(tmp) / "highlight.mp4"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            30.0,
            (32, 32),
        )
        for index in range(frame_count):
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            frame[:, :] = (index * 20, 40, 80)
            writer.write(frame)
        writer.release()
        return video_path.read_bytes()


def test_clips_from_source_ranges_streams_without_loading_all_source_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Range ingest cuts inclusive clips without storing every source frame."""
    import hoop_vision.library.upload as upload_mod

    def fail_read(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("production path must not call read_video_frames")

    monkeypatch.setattr("hoop_vision.pose.extract.read_video_frames", fail_read)
    if hasattr(upload_mod, "read_video_frames"):
        monkeypatch.setattr(upload_mod, "read_video_frames", fail_read)

    clips = clips_from_source_ranges(
        "highlight.mp4",
        _source_mp4_bytes(),
        [
            {"start_frame": 2, "end_frame": 5, "click_x": 10, "click_y": 20, "click_frame": 5},
            {"start_frame": 0, "end_frame": 1},
        ],
    )

    assert [clip.filename for clip in clips] == ["highlight-1.mp4", "highlight-2.mp4"]
    assert clips[0].click_frame == 3
    assert clips[0].click_x == 10.0
    assert clips[0].click_y == 20.0
    assert clips[1].click_frame == 0
    assert clips[0].video_bytes
    assert clips[1].video_bytes


def test_clips_from_source_ranges_keeps_validation_errors() -> None:
    """Empty ranges, unreadable video, and out-of-range cuts keep their errors."""
    with pytest.raises(LibraryUploadError, match="at least one clip"):
        clips_from_source_ranges("highlight.mp4", b"", [{"start_frame": 0, "end_frame": 1}])
    with pytest.raises(LibraryUploadError, match="ranges must contain at least one clip"):
        clips_from_source_ranges("highlight.mp4", _source_mp4_bytes(), [])
    with pytest.raises(LibraryUploadError):
        clips_from_source_ranges(
            "highlight.mp4", b"not-a-video", [{"start_frame": 0, "end_frame": 1}]
        )
    with pytest.raises(LibraryUploadError, match="range is empty or out of range"):
        clips_from_source_ranges(
            "highlight.mp4",
            _source_mp4_bytes(),
            [{"start_frame": 0, "end_frame": 20}],
        )


def test_clips_from_source_ranges_falls_back_when_metadata_undercounts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Range ingest uses the decoded count when a kept range is past metadata."""

    def undercount(_path: Path, *, max_seconds: float | None = None) -> tuple[int, float]:
        return 4, 30.0

    monkeypatch.setattr("hoop_vision.library.upload.inspect_video_timing", undercount)
    clips = clips_from_source_ranges(
        "highlight.mp4",
        _source_mp4_bytes(frame_count=8),
        [{"start_frame": 5, "end_frame": 7}],
    )
    assert len(clips) == 1
    assert clips[0].filename == "highlight-1.mp4"
    assert clips[0].video_bytes
