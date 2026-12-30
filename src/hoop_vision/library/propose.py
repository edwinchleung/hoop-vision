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
    COCO17_COUNT,
    estimate_crop_pose,
    extract_pose_in_roi,
    inspect_video_timing,
    iter_video_frame_range,
    iter_video_frames,
    load_rtmw3d,
    probe_video,
    source_duration_limit_message,
)

LockScene = Callable[..., object]
PoseScene = Callable[..., tuple[np.ndarray, np.ndarray]]

_cached_detector: BasketballDetector | None = None
_cached_pose_model: object | None = None


def reset_find_shots_model_cache() -> None:
    """Clear cached Find shots detector and pose model."""
    global _cached_detector, _cached_pose_model
    _cached_detector = None
    _cached_pose_model = None


def scan_scene_ranges(video_path: Path) -> dict[str, object]:
    """Return fps, frame count, and inclusive camera-cut scene spans."""
    if fixture_mode():
        frame_count, fps = inspect_video_timing(video_path, max_seconds=MAX_SOURCE_SECONDS)
        scenes: list[dict[str, int]] = []
        if frame_count >= 3:
            scenes = [{"start_frame": 0, "end_frame": frame_count - 1}]
        return {"frame_count": frame_count, "fps": float(fps), "scenes": scenes}

    frames, fps = iter_video_frames(video_path)
    if fps <= 0.0:
        frames.close()
        raise ValueError(f"video fps must be positive: {video_path}")
    frame_count = 0

    def counted_frames() -> Iterator[np.ndarray]:
        nonlocal frame_count
        try:
            for frame in frames:
                frame_count += 1
                if (float(frame_count) / fps) > MAX_SOURCE_SECONDS:
                    raise ValueError(source_duration_limit_message(MAX_SOURCE_SECONDS))
                yield frame
            if frame_count == 0:
                raise ValueError(f"video has no frames: {video_path}")
        finally:
            frames.close()

    cuts = scene_cut_frames(counted_frames(), fps=fps)
    spans = scene_ranges(frame_count, cuts)
    scene_list = [{"start_frame": start, "end_frame": end} for start, end in spans]
    return {"frame_count": frame_count, "fps": float(fps), "scenes": scene_list}


def propose_shot_ranges(
    video_path: Path,
    *,
    source_type: str,
    shooting_side: str,
    click_xy: tuple[float, float],
    click_frame: int,
    scene_start: int,
    scene_end: int,
    jersey_number: int | None = None,
    team_color: str | None = None,
    lock_scene: LockScene | None = None,
    pose_scene: PoseScene | None = None,
) -> dict[str, object]:
    """Return source fps, frame count, proposed ranges, and scene-local pose."""
    frame_count, fps = inspect_video_timing(video_path, max_seconds=MAX_SOURCE_SECONDS)
    if scene_end >= frame_count or click_frame >= frame_count:
        frame_count, fps = probe_video(video_path, max_seconds=MAX_SOURCE_SECONDS)
    if scene_start < 0 or scene_end >= frame_count or scene_start > scene_end:
        raise ValueError("scene bounds are empty or out of range")
    remap_click_frame(click_frame, scene_start, scene_end)

    if fixture_mode():
        ranges: list[dict[str, int]] = []
        if scene_end - scene_start + 1 >= 3:
            ranges = [{"start_frame": scene_start, "end_frame": scene_end}]
        keypoints_2d, scores = _fixture_scene_pose(scene_end - scene_start + 1)
        return _propose_result(
            frame_count,
            fps,
            ranges,
            scene_start,
            keypoints_2d,
            scores,
        )

    detector, pose_model = _find_shots_models(lock_scene, pose_scene)
    scene_iter = iter_video_frame_range(video_path, scene_start, scene_end)
    try:
        first = next(scene_iter)
    except StopIteration as exc:
        scene_iter.close()
        raise ValueError("scene bounds are empty or out of range") from exc
    height, width = first.shape[:2]
    local_click = remap_click_frame(click_frame, scene_start, scene_end)

    def lock_frames() -> Iterator[np.ndarray]:
        try:
            yield first
            yield from scene_iter
        finally:
            scene_iter.close()

    def pose_frames() -> Iterator[np.ndarray]:
        return iter_video_frame_range(video_path, scene_start, scene_end)

    proposed: list[dict[str, int]] = []
    try:
        crop_boxes = _lock_scene_crops(
            lock_frames,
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
        keypoints_2d, scores = _pose_scene_joints(
            pose_frames,
            crop_boxes,
            pose_model=pose_model,
            pose_scene=pose_scene,
        )
    except (ValueError, FileNotFoundError, RuntimeError):
        return _propose_result(frame_count, fps, [], scene_start, [], [])
    finally:
        scene_iter.close()

    windows = attempt_windows(
        keypoints_2d,
        shooting_side,
        fps=fps,
        scene_start=scene_start,
        scene_end=scene_end,
    )
    for window_start, window_end in windows:
        proposed.append({"start_frame": window_start, "end_frame": window_end})
    proposed.sort(key=lambda item: item["start_frame"])
    return _propose_result(
        frame_count,
        fps,
        proposed,
        scene_start,
        keypoints_2d,
        scores,
    )


def _find_shots_models(
    lock_scene: LockScene | None,
    pose_scene: PoseScene | None,
) -> tuple[BasketballDetector | None, object | None]:
    """Load Find shots models once and reuse them across jobs."""
    global _cached_detector, _cached_pose_model
    detector = None
    pose_model = None
    if lock_scene is None:
        if _cached_detector is None:
            _cached_detector = load_basketball_detector()
        detector = _cached_detector
    if pose_scene is None:
        if _cached_pose_model is None:
            _cached_pose_model = load_rtmw3d()
        pose_model = _cached_pose_model
    return detector, pose_model


def _propose_result(
    frame_count: int,
    fps: float,
    ranges: list[dict[str, int]],
    scene_start: int,
    keypoints_2d: np.ndarray | list[object],
    scores: np.ndarray | list[object],
) -> dict[str, object]:
    return {
        "frame_count": frame_count,
        "fps": float(fps),
        "ranges": ranges,
        "scene_start": scene_start,
        "keypoints_2d": _nested_list(keypoints_2d),
        "scores": _nested_list(scores),
    }


def _nested_list(values: np.ndarray | list[object]) -> list[object]:
    """Convert pose arrays to JSON-safe nested lists."""
    if isinstance(values, list):
        return values
    return np.asarray(values).tolist()


def _fixture_scene_pose(frame_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return finite drawable COCO-17 joints and scores for fixture Find shots."""
    keypoints_2d = np.zeros((frame_count, COCO17_COUNT, 2), dtype=np.float64)
    scores = np.full((frame_count, COCO17_COUNT), 0.95, dtype=np.float64)
    for frame in range(frame_count):
        lift = float(frame)
        pose = keypoints_2d[frame]
        pose[0] = (80.0, 28.0 - lift)
        pose[1] = (74.0, 24.0 - lift)
        pose[2] = (86.0, 24.0 - lift)
        pose[3] = (70.0, 28.0 - lift)
        pose[4] = (90.0, 28.0 - lift)
        pose[5] = (62.0, 48.0 - lift)
        pose[6] = (98.0, 48.0 - lift)
        pose[7] = (54.0, 70.0 - lift)
        pose[8] = (108.0, 62.0 - 2.0 * lift)
        pose[9] = (50.0, 92.0 - lift)
        pose[10] = (112.0, 40.0 - 3.0 * lift)
        pose[11] = (68.0, 88.0)
        pose[12] = (92.0, 88.0)
        pose[13] = (66.0, 118.0)
        pose[14] = (96.0, 118.0)
        pose[15] = (64.0, 146.0)
        pose[16] = (98.0, 146.0)
    return keypoints_2d, scores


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
) -> tuple[np.ndarray, np.ndarray]:
    if pose_scene is not None:
        return pose_scene(frames, crop_boxes)
    if pose_model is None:
        raise ValueError("pose model is required")

    def estimator(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return estimate_crop_pose(pose_model, crop_bgr)

    pose_frames = frames()
    with closing(pose_frames):
        _keypoints_3d, keypoints_2d, scores = extract_pose_in_roi(
            pose_frames,
            crop_boxes,
            estimator,
        )
    return keypoints_2d, scores
