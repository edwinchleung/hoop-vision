"""Propose highlight attempt ranges from a source video and shooter click."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

import numpy as np

from hoop_vision.app.pipeline import fixture_mode
from hoop_vision.ingest.clip_lock import lock_clip
from hoop_vision.ingest.detect import BasketballDetector, load_basketball_detector
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.library.split import (
    MAX_SOURCE_SECONDS,
    attempt_windows,
    remap_click_frame,
    scene_cut_frames,
    scene_ranges,
)
from hoop_vision.pose.extract import (
    estimate_crop_pose,
    extract_pose_in_roi,
    iter_video_frame_range,
    iter_video_frames,
    load_rtmw3d,
    probe_video,
)

LockScene = Callable[..., object]
PoseScene = Callable[..., np.ndarray]


def propose_shot_ranges(
    video_path: Path,
    *,
    source_type: str,
    shooting_side: str,
    click_xy: tuple[float, float],
    click_frame: int,
    jersey_number: int | None = None,
    team_color: str | None = None,
    lock_scene: LockScene | None = None,
    pose_scene: PoseScene | None = None,
) -> dict[str, object]:
    """Return source fps, frame count, and proposed inclusive attempt ranges."""
    frame_count, fps = probe_video(video_path, max_seconds=MAX_SOURCE_SECONDS)
    if fixture_mode():
        ranges: list[dict[str, int]] = []
        if frame_count >= 3:
            ranges = [{"start_frame": 0, "end_frame": frame_count - 1}]
        return {"frame_count": frame_count, "fps": float(fps), "ranges": ranges}

    detector = None if lock_scene is not None else load_basketball_detector()
    pose_model = None if pose_scene is not None else load_rtmw3d()
    cut_frames, _cut_fps = iter_video_frames(video_path)
    with closing(cut_frames):
        cuts = scene_cut_frames(cut_frames)
    size_frames, _size_fps = iter_video_frames(video_path)
    with closing(size_frames):
        first = next(size_frames)
        height, width = first.shape[:2]
    proposed: list[dict[str, int]] = []
    for start, end in scene_ranges(frame_count, cuts):
        if click_frame < start or click_frame > end:
            continue
        local_click = remap_click_frame(click_frame, start, end)

        def scene_frames(start: int = start, end: int = end) -> Iterator[np.ndarray]:
            return iter_video_frame_range(video_path, start, end)

        try:
            crop_boxes = _lock_scene_crops(
                scene_frames,
                source_type,
                width,
                height,
                click_xy=click_xy,
                click_frame=local_click,
                jersey_number=jersey_number,
                team_color=team_color,
                detector=detector,
                lock_scene=lock_scene,
            )
            keypoints_2d = _pose_scene_joints(
                scene_frames,
                crop_boxes,
                pose_model=pose_model,
                pose_scene=pose_scene,
            )
        except (ValueError, FileNotFoundError, RuntimeError):
            continue
        windows = attempt_windows(
            keypoints_2d,
            shooting_side,
            fps=fps,
            scene_start=start,
            scene_end=end,
        )
        for window_start, window_end in windows:
            proposed.append({"start_frame": window_start, "end_frame": window_end})
    proposed.sort(key=lambda item: item["start_frame"])
    return {"frame_count": frame_count, "fps": float(fps), "ranges": proposed}


def _lock_scene_crops(
    frames: Callable[[], Iterator[np.ndarray]],
    source_type: str,
    frame_width: int,
    frame_height: int,
    *,
    click_xy: tuple[float, float],
    click_frame: int,
    jersey_number: int | None,
    team_color: str | None,
    detector: BasketballDetector | None,
    lock_scene: LockScene | None,
) -> list[PersonBox]:
    locker = lock_clip if lock_scene is None else lock_scene
    result = locker(
        frames,
        source_type,
        frame_width,
        frame_height,
        click_xy=click_xy,
        click_frame=click_frame,
        jersey_number=jersey_number,
        team_color=team_color,
        detector=detector,
    )
    return list(result.crop_boxes)


def _pose_scene_joints(
    frames: Callable[[], Iterator[np.ndarray]],
    crop_boxes: list[PersonBox],
    *,
    pose_model: object | None,
    pose_scene: PoseScene | None,
) -> np.ndarray:
    if pose_scene is not None:
        return pose_scene(frames, crop_boxes)
    if pose_model is None:
        raise ValueError("pose model is required")

    def estimator(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return estimate_crop_pose(pose_model, crop_bgr)

    pose_frames = frames()
    with closing(pose_frames):
        _keypoints_3d, keypoints_2d, _scores = extract_pose_in_roi(
            pose_frames,
            crop_boxes,
            estimator,
        )
    return keypoints_2d
