"""Clip lock model reuse and phone ball-detection skip (library Task 7)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from hoop_vision.ingest.detect import BallBox, BasketballDetector, detect_frame
from hoop_vision.ingest.phone import PersonBox

FRAME_COUNT = 20
JOINT_COUNT = 17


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


class _RaisingModel:
    def __call__(self, *_args: object, **_kwargs: object) -> object:
        raise AssertionError("ball model must not run on phone clips")


class _StubBoxes:
    def __init__(
        self,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[int] | None = None,
    ) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4) if xyxy else np.zeros((0, 4))
        self.conf = np.asarray(conf, dtype=np.float64).reshape(-1) if conf else np.zeros((0,))
        self.cls = (
            np.asarray(cls, dtype=np.float64).reshape(-1)
            if cls is not None
            else np.zeros((self.xyxy.shape[0],))
        )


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
        self.names = names or {4: "Player"}

    def __call__(self, _frame: np.ndarray, verbose: bool = False) -> list[_StubResult]:
        del verbose
        return [self._result]


def _phone_stub_detector() -> BasketballDetector:
    player = _box(10.0, 10.0, 40.0, 90.0)
    return BasketballDetector(
        player_weights=Path("players.pt"),
        ball_weights=Path("ball.pt"),
        player_model=_StubYolo(
            xyxy=[player.as_xyxy()],
            conf=[0.95],
            cls=[4],
            names={4: "Player"},
        ),
        ball_model=_RaisingModel(),
    )


def _box(x1: float, y1: float, x2: float, y2: float) -> PersonBox:
    return PersonBox(x1=x1, y1=y1, x2=x2, y2=y2)


def test_multi_player_phone_clip_without_cue_raises() -> None:
    """Library-style phone lock fails when two players appear without a cue."""
    from hoop_vision.ingest.clip_lock import lock_clip

    player_a = _box(10.0, 10.0, 40.0, 90.0)
    player_b = _box(180.0, 10.0, 280.0, 150.0)
    detector = BasketballDetector(
        player_weights=Path("players.pt"),
        ball_weights=Path("ball.pt"),
        player_model=_StubYolo(
            xyxy=[player_a.as_xyxy(), player_b.as_xyxy()],
            conf=[0.9, 0.85],
            cls=[4, 4],
        ),
        ball_model=_RaisingModel(),
    )
    frame = np.zeros((200, 300, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="click or jersey"):
        lock_clip([frame], "phone", 300, 200, detector=detector)


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_lock_clip_accepts_a_video_path(tmp_path: Path) -> None:
    """Locking from a clip path returns one crop box per decoded frame."""
    from hoop_vision.ingest.clip_lock import lock_clip

    video_path = tmp_path / "clip.mp4"
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    _write_mp4(video_path, [frame, frame])

    result = lock_clip(video_path, "phone", 120, 100, detector=_phone_stub_detector())

    assert len(result.crop_boxes) == 2
    assert result.crop_boxes[0].x2 - result.crop_boxes[0].x1 > 0.0


def test_lock_clip_reads_a_frame_factory_once() -> None:
    """A re-iterable factory is opened once for the fused lock pass."""
    from hoop_vision.ingest.clip_lock import lock_clip

    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    opens = {"count": 0}

    def factory():
        opens["count"] += 1
        return iter([frame, frame])

    result = lock_clip(factory, "phone", 120, 100, detector=_phone_stub_detector())

    assert opens["count"] == 1
    assert len(result.crop_boxes) == 2


def test_phone_lock_and_crop_skips_ball_model() -> None:
    """Phone clips detect people only and never invoke the ball model."""
    from hoop_vision.ingest.clip_lock import lock_and_crop_frames

    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    boxes = lock_and_crop_frames(
        [frame] * 2,
        "phone",
        120,
        100,
        detector=_phone_stub_detector(),
    )
    assert len(boxes) == 2
    assert boxes[0].x2 - boxes[0].x1 > 0.0


def test_broadcast_lock_and_crop_uses_ball_near_shooter() -> None:
    """Broadcast clips still run ball detection and lock the ball-near player."""
    from hoop_vision.ingest.clip_lock import lock_and_crop_frames

    player_a = _box(10.0, 10.0, 40.0, 90.0)
    player_b = _box(180.0, 10.0, 280.0, 150.0)
    ball_near_a = BallBox(x1=22.0, y1=70.0, x2=32.0, y2=80.0, score=0.9)
    detector = BasketballDetector(
        player_weights=Path("players.pt"),
        ball_weights=Path("ball.pt"),
        player_model=_StubYolo(
            xyxy=[player_a.as_xyxy(), player_b.as_xyxy()],
            conf=[0.9, 0.85],
            cls=[4, 4],
        ),
        ball_model=_StubYolo(
            xyxy=[ball_near_a.as_xyxy()],
            conf=[0.9],
            cls=[0],
            names={0: "Ball"},
        ),
    )
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    boxes = lock_and_crop_frames(
        [frame, frame],
        "broadcast",
        300,
        200,
        click_xy=(20.0, 40.0),
        detector=detector,
    )
    assert boxes[0].x2 < 150.0
    assert boxes[1].x1 == boxes[0].x1


def test_detect_frame_still_returns_people_and_ball() -> None:
    """Full-frame detection keeps returning both people and ball for callers that need both."""
    player = _box(10.0, 10.0, 40.0, 90.0)
    detector = BasketballDetector(
        player_weights=Path("players.pt"),
        ball_weights=Path("ball.pt"),
        player_model=_StubYolo(xyxy=[player.as_xyxy()], conf=[0.9], cls=[4]),
        ball_model=_StubYolo(
            xyxy=[[22.0, 70.0, 32.0, 80.0]], conf=[0.8], cls=[0], names={0: "Ball"}
        ),
    )
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    people, ball = detect_frame(detector, frame)
    assert len(people) == 1
    assert ball is not None
    assert ball.x1 == pytest.approx(22.0)


def test_build_library_default_path_loads_models_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Default build_library loads detector and pose once across multiple clips."""
    import json

    from hoop_vision.match.build import build_library

    library_root = tmp_path / "library"
    library_root.mkdir()
    frame = np.zeros((120, 80, 3), dtype=np.uint8)
    _write_mp4(library_root / "a.mp4", [frame] * FRAME_COUNT)
    _write_mp4(library_root / "b.mp4", [frame] * FRAME_COUNT)
    manifest = library_root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "players": [
                    {
                        "player_id": "alpha",
                        "player_name": "Alpha",
                        "clip": "a.mp4",
                        "shot_id": "a",
                        "source_type": "phone",
                    },
                    {
                        "player_id": "beta",
                        "player_name": "Beta",
                        "clip": "b.mp4",
                        "shot_id": "b",
                        "source_type": "phone",
                    },
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    load_detector_calls = 0
    load_pose_calls = 0

    def counting_load_detector(*_args: object, **_kwargs: object) -> BasketballDetector:
        nonlocal load_detector_calls
        load_detector_calls += 1
        return _phone_stub_detector()

    def counting_load_pose(*_args: object, **_kwargs: object) -> object:
        nonlocal load_pose_calls
        load_pose_calls += 1
        return object()

    monkeypatch.setattr("hoop_vision.match.build.load_basketball_detector", counting_load_detector)
    monkeypatch.setattr("hoop_vision.match.build.load_rtmw3d", counting_load_pose)
    frame = np.zeros((120, 80, 3), dtype=np.uint8)
    monkeypatch.setattr(
        "hoop_vision.pose.clip.probe_video",
        lambda _path: (FRAME_COUNT, 30.0),
    )
    monkeypatch.setattr(
        "hoop_vision.pose.clip.iter_video_frames",
        lambda _path: (iter([frame] * FRAME_COUNT), 30.0),
    )
    monkeypatch.setattr(
        "hoop_vision.pose.clip.estimate_crop_pose",
        lambda _model, _crop: (
            np.zeros((JOINT_COUNT, 3), dtype=np.float32),
            np.zeros((JOINT_COUNT, 2), dtype=np.float32),
            np.full(JOINT_COUNT, 0.95, dtype=np.float32),
        ),
    )

    def fake_pose(_frames: object, _boxes: object, _est: object) -> tuple[np.ndarray, ...]:
        keypoints_2d = _jumpshot_joints()
        keypoints_3d = np.zeros((FRAME_COUNT, JOINT_COUNT, 3), dtype=np.float32)
        keypoints_3d[:, :, :2] = keypoints_2d
        scores = np.full((FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32)
        return keypoints_3d, keypoints_2d, scores

    monkeypatch.setattr("hoop_vision.pose.clip.extract_pose_in_roi", fake_pose)
    monkeypatch.setattr(
        "hoop_vision.match.build.model_weight_hashes",
        lambda *_args, **_kwargs: {"detector": "d", "pose": "p"},
    )

    index_path = build_library(
        library_root,
        manifest,
        processed_root=tmp_path / "processed",
        catalog_path=tmp_path / "catalog" / "shots.sqlite",
    )

    assert load_detector_calls == 1
    assert load_pose_calls == 1
    assert index_path.is_file()
