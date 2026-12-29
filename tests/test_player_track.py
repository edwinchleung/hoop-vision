"""CPU tests for Ultralytics player tracking wrapper."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from hoop_vision.ingest.detect import BasketballDetector
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.ingest.track import (
    BYTE_TRACK_TRACKER,
    PLAYER_REID_WEIGHTS_NAME,
    player_reid_weights_path,
    resolve_tracker_config,
    track_players,
)


class _StubBoxes:
    def __init__(
        self,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[int] | None = None,
        ids: list[int] | None = None,
    ) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4) if xyxy else np.zeros((0, 4))
        self.conf = np.asarray(conf, dtype=np.float64).reshape(-1) if conf else np.zeros((0,))
        self.cls = (
            np.asarray(cls, dtype=np.float64).reshape(-1)
            if cls is not None
            else np.zeros((self.xyxy.shape[0],))
        )
        self.id = (
            np.asarray(ids, dtype=np.float64).reshape(-1) if ids is not None else np.zeros((0,))
        )


class _StubResult:
    def __init__(self, boxes: _StubBoxes) -> None:
        self.boxes = boxes


class _TrackRecordingModel:
    def __init__(self, per_frame: list[_StubResult]) -> None:
        self._per_frame = per_frame
        self.calls: list[dict[str, object]] = []
        self.names = {0: "player"}

    def track(
        self,
        frame: np.ndarray,
        *,
        persist: bool,
        tracker: str,
        verbose: bool = False,
    ) -> list[_StubResult]:
        del frame, verbose
        self.calls.append({"persist": persist, "tracker": tracker})
        index = len(self.calls) - 1
        return [self._per_frame[index]]


def _detector(model: _TrackRecordingModel) -> BasketballDetector:
    return BasketballDetector(
        player_weights=Path("player.pt"),
        ball_weights=Path("ball.pt"),
        player_model=model,
        ball_model=MagicMock(),
    )


def test_missing_reid_selects_bytetrack(tmp_path: Path) -> None:
    model_root = tmp_path / "models"
    model_root.mkdir()
    assert not player_reid_weights_path(model_root).is_file()

    assert resolve_tracker_config(model_root) == BYTE_TRACK_TRACKER


def test_present_reid_selects_botsort_with_local_onnx(tmp_path: Path) -> None:
    model_root = tmp_path / "models"
    model_root.mkdir()
    reid_path = model_root / PLAYER_REID_WEIGHTS_NAME
    reid_path.write_bytes(b"\x00onnx")

    tracker = resolve_tracker_config(model_root)
    assert tracker.endswith(".yaml")
    text = Path(tracker).read_text(encoding="utf-8")
    assert "with_reid: true" in text
    assert reid_path.as_posix() in text
    assert "yolo26n-reid" not in text
    assert "model: auto" not in text


def test_track_results_map_to_tracked_person_and_person_box() -> None:
    frame_a = _StubResult(_StubBoxes([[10, 20, 30, 40]], [0.9], cls=[0], ids=[3]))
    frame_b = _StubResult(_StubBoxes([[11, 21, 31, 41]], [0.8], cls=[0], ids=[3]))
    model = _TrackRecordingModel([frame_a, frame_b])
    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(2)]

    tracked = track_players(frames, _detector(model), model_root=Path("/unused"))

    assert len(tracked) == 2
    assert tracked[0][0].track_id == 3
    assert tracked[0][0].box == PersonBox(x1=10, y1=20, x2=30, y2=40, score=0.9)
    assert tracked[1][0].track_id == 3
    assert tracked[1][0].box.x1 == 11


def test_track_uses_persist_true(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_root = tmp_path / "models"
    model_root.mkdir()
    monkeypatch.chdir(tmp_path)

    frame = _StubResult(_StubBoxes([[0, 0, 10, 10]], [1.0], cls=[0], ids=[1]))
    model = _TrackRecordingModel([frame])
    track_players([np.zeros((8, 8, 3), dtype=np.uint8)], _detector(model), model_root=model_root)

    assert model.calls == [{"persist": False, "tracker": BYTE_TRACK_TRACKER}]


def test_tracker_resets_persist_on_the_first_frame(tmp_path: Path) -> None:
    """A new clip starts with persist=False so reused detectors do not keep old tracks."""
    model_root = tmp_path / "models"
    model_root.mkdir()
    frame_a = _StubResult(_StubBoxes([[0, 0, 10, 10]], [1.0], cls=[0], ids=[1]))
    frame_b = _StubResult(_StubBoxes([[1, 1, 11, 11]], [1.0], cls=[0], ids=[1]))
    model = _TrackRecordingModel([frame_a, frame_b])
    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(2)]

    track_players(frames, _detector(model), model_root=model_root)

    assert [call["persist"] for call in model.calls] == [False, True]


def test_stacked_partial_boxes_merge_into_one_track() -> None:
    """Upper and lower body tracks of one player merge into a single shooter box."""
    frame = _StubResult(
        _StubBoxes(
            [[10, 10, 40, 50], [12, 48, 38, 90]],
            [0.9, 0.8],
            cls=[0, 0],
            ids=[1, 2],
        )
    )
    model = _TrackRecordingModel([frame])

    tracked = track_players([np.zeros((100, 80, 3), dtype=np.uint8)], _detector(model))

    assert len(tracked[0]) == 1
    assert tracked[0][0].box.y1 == 10
    assert tracked[0][0].box.y2 == 90


def test_non_player_classes_are_filtered() -> None:
    frame = _StubResult(
        _StubBoxes(
            [[0, 0, 10, 10], [20, 20, 30, 30]],
            [0.9, 0.8],
            cls=[0, 1],
            ids=[1, 2],
        )
    )
    model = _TrackRecordingModel([frame])
    model.names = {0: "player", 1: "ball"}

    tracked = track_players([np.zeros((40, 40, 3), dtype=np.uint8)], _detector(model))

    assert len(tracked[0]) == 1
    assert tracked[0][0].track_id == 1


def test_track_players_accepts_a_frame_iterator() -> None:
    """Tracking walks a one-shot frame iterator without requiring a stored list."""
    frame_a = _StubResult(_StubBoxes([[10, 20, 30, 40]], [0.9], cls=[0], ids=[3]))
    frame_b = _StubResult(_StubBoxes([[11, 21, 31, 41]], [0.8], cls=[0], ids=[3]))
    model = _TrackRecordingModel([frame_a, frame_b])
    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(2)]

    tracked = track_players(iter(frames), _detector(model), model_root=Path("/unused"))

    assert len(tracked) == 2
    assert tracked[0][0].track_id == 3
    assert tracked[1][0].box.x1 == 11
