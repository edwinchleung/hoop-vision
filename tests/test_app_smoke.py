"""Jumpshot Creator view helpers, fixture upload, and catalog writes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from hoop_vision.app.pipeline import (
    fixture_match_pose_arrays,
    fixture_pose_arrays,
    process_upload,
)
from hoop_vision.app.view import (
    align_match_pose_to_user,
    aligned_match_indexes,
    coaching_notes,
    composite_card,
    dual_playback_frames,
    fixture_match_result,
    quality_warning,
)
from hoop_vision.data import list_shots, load_shot
from hoop_vision.ingest.detect import BasketballDetector, detect_frame
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.match.match import CoachingDeltas, MatchResult
from hoop_vision.shot.features import analyze_shot
from hoop_vision.versioning import file_sha256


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
    match_pose = fixture_match_pose_arrays()
    user_frames, match_frames = dual_playback_frames(
        pose["keypoints_2d"],
        pose["scores"],
        match_pose["keypoints_2d"],
        match_pose["scores"],
    )
    assert user_frames.shape[0] == match_frames.shape[0] == pose["keypoints_2d"].shape[0]
    assert user_frames.ndim == 4 and user_frames.shape[-1] == 3
    assert match_frames.shape == user_frames.shape
    assert user_frames.dtype == np.uint8
    assert not np.array_equal(pose["keypoints_2d"], match_pose["keypoints_2d"])
    assert not np.array_equal(user_frames, match_frames)


def test_dual_playback_aligns_dip_set_and_release() -> None:
    """Match frames line up with user dip, set, and release instead of raw index."""
    user = _phased_jumpshot()
    match = _phased_jumpshot(frame_count=30, dip=8, set_frame=16, release=22)
    indexes = aligned_match_indexes(user, match)
    assert indexes[4] == 8
    assert indexes[10] == 16
    assert indexes[14] == 22
    scores = np.full(user.shape[:2], 0.95, dtype=np.float32)
    match_scores = np.full(match.shape[:2], 0.95, dtype=np.float32)
    user_frames, match_frames = dual_playback_frames(user, scores, match, match_scores)
    assert user_frames.shape[0] == match_frames.shape[0] == user.shape[0]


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
    assert loaded.meta.model_ids.detector
    assert loaded.meta.model_ids.pose
    assert loaded.meta.model_hashes.detector
    assert loaded.meta.model_hashes.pose
    assert loaded.keypoints_2d.shape[1] == 17


def test_align_match_pose_to_user_matches_frame_count() -> None:
    """Aligned match arrays share the user clip frame count."""
    user = fixture_pose_arrays()["keypoints_2d"]
    match = fixture_match_pose_arrays()["keypoints_2d"][:4]
    match_scores = fixture_match_pose_arrays()["scores"][:4]
    aligned_joints, aligned_scores = align_match_pose_to_user(
        user,
        match,
        match_scores,
        shooting_side="right",
        dtw_path=fixture_match_result().upper_dtw_path,
    )
    assert aligned_joints.shape[0] == user.shape[0]
    assert aligned_scores.shape[0] == user.shape[0]


def test_process_upload_emits_pipeline_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixture uploads report upload, lock, pose, and match stages."""
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    stages: list[str] = []
    process_upload(
        b"fixture-bytes",
        "clip.mp4",
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
        shot_id="upload-stages",
        on_stage=stages.append,
    )
    assert stages == ["upload", "lock", "pose", "match"]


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
    assert not result.match_pose_placeholder
    assert result.match_pose_player_id == "booker"
    assert result.match_keypoints_2d is not None
    assert result.match_keypoints_2d.shape[0] == result.record.meta.frame_count
    assert not np.array_equal(result.user_frames, result.match_frames)


def test_detect_frame_reads_person_and_ball_boxes() -> None:
    """Per-frame detection returns person boxes and the highest-score ball."""
    detector = BasketballDetector(
        player_weights=Path("players.pt"),
        ball_weights=Path("ball.pt"),
        player_model=_StubYolo(
            xyxy=[[10.0, 20.0, 40.0, 80.0], [50.0, 10.0, 90.0, 70.0]],
            conf=[0.9, 0.8],
        ),
        ball_model=_StubYolo(xyxy=[[12.0, 14.0, 18.0, 20.0]], conf=[0.7]),
    )
    people, ball = detect_frame(detector, np.zeros((100, 120, 3), dtype=np.uint8))
    assert len(people) == 2
    assert people[0].as_xyxy() == [10.0, 20.0, 40.0, 80.0]
    assert people[1].as_xyxy() == [50.0, 10.0, 90.0, 70.0]
    assert people[0].score == pytest.approx(0.9)
    assert people[1].score == pytest.approx(0.8)
    assert ball is not None
    assert ball.x1 == 12.0
    assert ball.score == pytest.approx(0.7)


def test_detect_frame_keeps_player_and_ball_classes_only() -> None:
    """Multi-class basketball detectors drop hoop, ref, and overlay boxes."""
    detector = BasketballDetector(
        player_weights=Path("players.pt"),
        ball_weights=Path("ball.pt"),
        player_model=_StubYolo(
            xyxy=[[10.0, 20.0, 40.0, 80.0], [1.0, 1.0, 8.0, 8.0], [50.0, 10.0, 70.0, 40.0]],
            conf=[0.9, 0.95, 0.88],
            cls=[4, 0, 2],
            names={0: "Ball", 2: "Hoop", 4: "Player"},
        ),
        ball_model=_StubYolo(
            xyxy=[[12.0, 14.0, 18.0, 20.0], [30.0, 30.0, 50.0, 70.0]],
            conf=[0.7, 0.99],
            cls=[0, 4],
            names={0: "Ball", 4: "Player"},
        ),
    )
    people, ball = detect_frame(detector, np.zeros((100, 120, 3), dtype=np.uint8))
    assert len(people) == 1
    assert people[0].as_xyxy() == [10.0, 20.0, 40.0, 80.0]
    assert ball is not None
    assert ball.as_xyxy() == [12.0, 14.0, 18.0, 20.0]


def test_detect_frame_merges_stacked_partial_player_boxes() -> None:
    """Upper-body and lower-body player boxes on one shooter become one box."""
    detector = BasketballDetector(
        player_weights=Path("players.pt"),
        ball_weights=Path("ball.pt"),
        player_model=_StubYolo(
            xyxy=[[20.0, 10.0, 80.0, 50.0], [22.0, 48.0, 78.0, 95.0]],
            conf=[0.91, 0.84],
            cls=[4, 4],
            names={4: "Player"},
        ),
        ball_model=_StubYolo(xyxy=[], conf=[]),
    )
    people, ball = detect_frame(detector, np.zeros((100, 120, 3), dtype=np.uint8))
    assert len(people) == 1
    assert people[0].as_xyxy() == [20.0, 10.0, 80.0, 95.0]
    assert people[0].score == pytest.approx(0.91)
    assert ball is None


def test_live_upload_errors_when_required_artifacts_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live uploads fail clearly when weights or library.json are missing."""
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    monkeypatch.setenv("HOOP_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="missing"):
        process_upload(
            b"not-a-video",
            "clip.mp4",
            processed_root=tmp_path / "processed",
            catalog_path=tmp_path / "catalog" / "shots.sqlite",
            shot_id="live-missing",
        )
    assert list_shots(catalog_path=tmp_path / "catalog" / "shots.sqlite") == []


def test_live_upload_locks_crops_and_stamps_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live uploads lock and crop the shooter, then stamp detector and pose models."""
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "basketball-players.pt").write_bytes(b"player-weights")
    (model_root / "basketball-ball.pt").write_bytes(b"ball-weights")
    (model_root / "rtmw3d-x.onnx").write_bytes(b"pose-weights")
    monkeypatch.setenv("HOOP_MODEL_ROOT", str(model_root))
    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))

    library_root = tmp_path / "library"
    _write_match_library(library_root, tmp_path / "library-src")

    video_bytes = _clip_bytes(tmp_path / "clip.mp4")
    crop_calls: list[PersonBox] = []
    pose_frames = {"index": 0}
    library_pose = _library_jumpshot()

    def fake_detect_people(_detector: object, _frame: np.ndarray) -> list[PersonBox]:
        return [PersonBox(x1=100.0, y1=50.0, x2=180.0, y2=190.0, score=0.95)]

    def fake_estimate(
        _model: object, crop_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        height, width = crop_bgr.shape[:2]
        crop_calls.append(PersonBox(x1=0.0, y1=0.0, x2=float(width), y2=float(height)))
        source = library_pose[pose_frames["index"]]
        pose_frames["index"] += 1
        joints = source.copy()
        joints[:, 0] *= float(width) / 120.0
        joints[:, 1] *= float(height) / 200.0
        scores = np.full((17,), 0.95, dtype=np.float32)
        joints_3d = np.zeros((17, 3), dtype=np.float32)
        joints_3d[:, :2] = joints
        return joints_3d, joints, scores

    monkeypatch.setattr(
        "hoop_vision.ingest.clip_lock.load_basketball_detector", lambda *_a, **_k: object()
    )
    monkeypatch.setattr("hoop_vision.ingest.clip_lock.detect_people_frame", fake_detect_people)
    monkeypatch.setattr("hoop_vision.pose.clip.load_rtmw3d", lambda *_a, **_k: object())
    monkeypatch.setattr("hoop_vision.pose.clip.estimate_crop_pose", fake_estimate)

    result = process_upload(
        video_bytes,
        "clip.mp4",
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
        shot_id="live-001",
    )

    assert crop_calls
    assert all(box.x2 < 320.0 and box.y2 < 240.0 for box in crop_calls)
    assert "cropped_body" not in result.quality_flags
    assert result.record.meta.model_ids.detector
    assert result.record.meta.model_ids.pose
    expected_detector = hashlib.sha256()
    expected_detector.update(file_sha256(model_root / "basketball-players.pt").encode("ascii"))
    expected_detector.update(file_sha256(model_root / "basketball-ball.pt").encode("ascii"))
    assert result.record.meta.model_hashes.detector == expected_detector.hexdigest()
    assert result.record.meta.model_hashes.pose
    assert result.match_pose_placeholder
    assert result.match.base_player_id
    assert result.match.upper_player_id
    assert not np.array_equal(result.user_frames, result.match_frames)


class _StubBoxes:
    def __init__(
        self,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[int] | None = None,
    ) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls if cls is not None else [0] * len(xyxy), dtype=np.float32)


class _StubResult:
    def __init__(self, boxes: _StubBoxes) -> None:
        self.boxes = boxes


class _StubYolo:
    def __init__(
        self,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[int] | None = None,
        names: dict[int, str] | None = None,
    ) -> None:
        self._result = _StubResult(_StubBoxes(xyxy, conf, cls))
        self.names = names or {}

    def __call__(self, _frame: np.ndarray, verbose: bool = False) -> list[_StubResult]:
        del verbose
        return [self._result]


def _clip_bytes(path: Path, frame_count: int = 20) -> bytes:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    for index in range(frame_count):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:] = (20 + index, 40, 80)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def _write_match_library(library_root: Path, source_root: Path) -> None:
    from hoop_vision.data import save_shot
    from hoop_vision.match.library import build_library_from_records
    from hoop_vision.shot.features import analyze_shot, write_shot_features

    joints = _library_jumpshot()
    scores = np.full((joints.shape[0], 17), 0.95, dtype=np.float32)
    timestamps = np.arange(joints.shape[0], dtype=np.float32) / 30.0
    keypoints_3d = np.zeros((joints.shape[0], 17, 3), dtype=np.float32)
    keypoints_3d[:, :, :2] = joints
    record = save_shot(
        "lib-curry",
        keypoints_3d,
        joints,
        scores,
        timestamps,
        source_type="phone",
        fps=30.0,
        labels={"player_id": "curry"},
        processed_root=source_root / "processed",
        catalog_path=source_root / "catalog" / "shots.sqlite",
    )
    features = analyze_shot(record)
    write_shot_features(record.record_dir, features)
    loaded = load_shot(
        "lib-curry",
        record.meta.run_id,
        processed_root=source_root / "processed",
        catalog_path=source_root / "catalog" / "shots.sqlite",
    )
    build_library_from_records(library_root, [loaded])


def test_live_upload_passes_shooting_side_and_click(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live uploads honor shooting side and a shooter click when lock needs it."""
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "basketball-players.pt").write_bytes(b"player-weights")
    (model_root / "basketball-ball.pt").write_bytes(b"ball-weights")
    (model_root / "rtmw3d-x.onnx").write_bytes(b"pose-weights")
    monkeypatch.setenv("HOOP_MODEL_ROOT", str(model_root))
    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    _write_match_library(tmp_path / "library", tmp_path / "library-src")

    video_bytes = _clip_bytes(tmp_path / "clip.mp4")
    seen: dict[str, object] = {}
    pose_frames = {"index": 0}
    library_pose = _library_jumpshot()

    def fake_detect(_detector: object, _frame: np.ndarray) -> tuple[list[PersonBox], None]:
        return [PersonBox(x1=100.0, y1=50.0, x2=180.0, y2=190.0, score=0.95)], None

    def fake_estimate(
        _model: object, crop_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        height, width = crop_bgr.shape[:2]
        source = library_pose[pose_frames["index"]]
        pose_frames["index"] += 1
        joints = source.copy()
        joints[:, 0] *= float(width) / 120.0
        joints[:, 1] *= float(height) / 200.0
        scores = np.full((17,), 0.95, dtype=np.float32)
        joints_3d = np.zeros((17, 3), dtype=np.float32)
        joints_3d[:, :2] = joints
        return joints_3d, joints, scores

    def wrapped_analyze(record: object, shooting_side: str = "right") -> object:
        seen["shooting_side"] = shooting_side
        return analyze_shot(record, shooting_side="right")

    monkeypatch.setattr(
        "hoop_vision.ingest.clip_lock.load_basketball_detector", lambda *_a, **_k: object()
    )
    monkeypatch.setattr("hoop_vision.ingest.clip_lock.detect_frame", fake_detect)
    monkeypatch.setattr("hoop_vision.pose.clip.load_rtmw3d", lambda *_a, **_k: object())
    monkeypatch.setattr("hoop_vision.pose.clip.estimate_crop_pose", fake_estimate)
    monkeypatch.setattr("hoop_vision.app.pipeline.analyze_shot", wrapped_analyze)

    with pytest.raises(ValueError, match="click"):
        process_upload(
            video_bytes,
            "clip.mp4",
            processed_root=tmp_path / "processed",
            catalog_path=tmp_path / "catalog" / "shots.sqlite",
            shot_id="broadcast-miss",
            source_type="broadcast",
        )

    pose_frames["index"] = 0
    result = process_upload(
        video_bytes,
        "clip.mp4",
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
        shot_id="broadcast-click",
        source_type="broadcast",
        shooting_side="left",
        click_xy=(140.0, 120.0),
    )
    assert seen["shooting_side"] == "left"
    assert result.record.meta.source_type == "broadcast"
    assert result.match_pose_placeholder


def _phased_jumpshot(
    frame_count: int = 20,
    dip: int = 4,
    set_frame: int = 10,
    release: int = 14,
) -> np.ndarray:
    joints = np.zeros((frame_count, 17, 2), dtype=np.float64)
    for frame in range(frame_count):
        flex = frame / dip if frame <= dip else max(0.0, 1.0 - (frame - dip) / 6.0)
        if frame == dip:
            flex = 1.0
        if frame <= dip:
            wrist_y = 95.0 - 2.0 * frame * (4.0 / max(dip, 1))
        elif frame <= set_frame:
            wrist_y = 85.0 - 50.0 * (frame - dip) / (set_frame - dip)
        elif frame <= set_frame + 2:
            wrist_y = 40.0
        elif frame <= release:
            wrist_y = 40.0 - 22.0 * (frame - (set_frame + 2)) / max(release - (set_frame + 2), 1)
        else:
            wrist_y = 18.0 + 6.0 * (frame - release)
        if frame == set_frame:
            wrist_y = 35.0
        if frame == set_frame + 1:
            wrist_y = 40.0
        if frame == release:
            wrist_y = 18.0
        joints[frame, 0] = (60.0, 20.0)
        joints[frame, 5] = (40.0, 50.0)
        joints[frame, 6] = (80.0, 50.0)
        joints[frame, 7] = (35.0, 80.0)
        joints[frame, 8] = (85.0, 80.0)
        joints[frame, 9] = (35.0, 100.0)
        joints[frame, 10] = (90.0, wrist_y)
        joints[frame, 8, 1] = 0.5 * (50.0 + wrist_y)
        joints[frame, 11] = (48.0, 100.0 + 12.0 * flex)
        joints[frame, 12] = (72.0, 100.0 + 12.0 * flex)
        joints[frame, 13] = (48.0 - 22.0 * flex, 140.0)
        joints[frame, 14] = (72.0 + 22.0 * flex, 140.0)
        joints[frame, 15] = (40.0, 180.0)
        joints[frame, 16] = (80.0, 180.0)
    return joints


def _library_jumpshot(frame_count: int = 20) -> np.ndarray:
    joints = np.zeros((frame_count, 17, 2), dtype=np.float32)
    for frame in range(frame_count):
        flex = 1.0 if frame == 4 else max(0.0, 1.0 - abs(frame - 4) / 6.0)
        wrist_y = 95.0 - 4.0 * frame if frame <= 10 else 18.0 + 3.0 * (frame - 14)
        if frame == 10:
            wrist_y = 35.0
        if frame == 14:
            wrist_y = 18.0
        joints[frame, 0] = (60.0, 20.0)
        joints[frame, 5] = (40.0, 50.0)
        joints[frame, 6] = (80.0, 50.0)
        joints[frame, 7] = (35.0, 80.0)
        joints[frame, 8] = (85.0, 55.0)
        joints[frame, 9] = (35.0, 100.0)
        joints[frame, 10] = (90.0, wrist_y)
        joints[frame, 11] = (48.0, 100.0 + 12.0 * flex)
        joints[frame, 12] = (72.0, 100.0 + 12.0 * flex)
        joints[frame, 13] = (48.0 - 22.0 * flex, 140.0)
        joints[frame, 14] = (72.0 + 22.0 * flex, 140.0)
        joints[frame, 15] = (40.0, 180.0)
        joints[frame, 16] = (80.0, 180.0)
    return joints
