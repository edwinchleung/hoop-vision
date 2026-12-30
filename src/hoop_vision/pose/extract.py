"""Extract RTMW3D pose inside the shooter crop and catalog the shot."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from pathlib import Path

import numpy as np

from hoop_vision.data.records import save_shot
from hoop_vision.data.schema import ShotRecord
from hoop_vision.ingest.crop import load_crop_sidecar
from hoop_vision.ingest.detect import resolve_model_root
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.pose.overlay import draw_pose_overlay
from hoop_vision.pose.smooth import smooth_joints
from hoop_vision.qa.thresholds import DEFAULT_THRESHOLDS
from hoop_vision.versioning import file_sha256

POSE_MODEL_ID = "rtmw3d-x"
POSE_WEIGHTS_NAME = "rtmw3d-x.onnx"
COCO17_COUNT = 17
POSE_INPUT_SIZE = (288, 384)
OVERLAY_NAME = "overlay.mp4"


def source_duration_limit_message(max_seconds: float) -> str:
    """Return the reject message for a source longer than max_seconds."""
    if max_seconds >= 60.0 and float(max_seconds).is_integer() and int(max_seconds) % 60 == 0:
        minutes = int(max_seconds) // 60
        unit = "minute" if minutes == 1 else "minutes"
        return f"source video is longer than {minutes} {unit}"
    return f"source video is longer than {max_seconds:g} seconds"


PoseEstimator = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def pose_weights_path(model_root: str | Path | None = None) -> Path:
    """Return the local RTMW3D-X ONNX path under HOOP_MODEL_ROOT."""
    return resolve_model_root(model_root) / POSE_WEIGHTS_NAME


def resolve_pose_device(device: str | None = None) -> str:
    """Return the inference device from the argument, HOOP_DEVICE, or cpu."""
    if device:
        return device
    env_device = os.environ.get("HOOP_DEVICE", "").strip()
    if env_device:
        return env_device
    return "cpu"


def select_coco17(
    keypoints: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the 17 COCO body joints when the model emits a larger layout."""
    joints = np.asarray(keypoints)
    score_arr = np.asarray(scores)
    if joints.ndim != 3 or joints.shape[-1] not in {2, 3}:
        raise ValueError("keypoints must have shape [T, J, 2] or [T, J, 3]")
    if score_arr.shape != joints.shape[:2]:
        raise ValueError("scores must have shape [T, J]")
    if joints.shape[1] < COCO17_COUNT:
        raise ValueError("keypoints must include the 17 COCO body joints")
    return joints[:, :COCO17_COUNT], score_arr[:, :COCO17_COUNT]


def map_crop_keypoints_to_frame(keypoints_2d: np.ndarray, crop_box: PersonBox) -> np.ndarray:
    """Shift crop-local 2D keypoints into full-frame pixel coordinates."""
    joints = np.asarray(keypoints_2d, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[2] != 2:
        raise ValueError("keypoints_2d must have shape [T, J, 2]")
    mapped = joints.copy()
    mapped[:, :, 0] += float(crop_box.x1)
    mapped[:, :, 1] += float(crop_box.y1)
    return mapped


def crop_frame(frame: np.ndarray, crop_box: PersonBox) -> tuple[np.ndarray, PersonBox]:
    """Return the shooter ROI and the integer crop box used to slice the frame."""
    height, width = frame.shape[:2]
    x1 = int(np.floor(crop_box.x1))
    y1 = int(np.floor(crop_box.y1))
    x2 = int(np.ceil(crop_box.x2))
    y2 = int(np.ceil(crop_box.y2))
    x1 = min(max(x1, 0), width)
    y1 = min(max(y1, 0), height)
    x2 = min(max(x2, 0), width)
    y2 = min(max(y2, 0), height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("crop box is degenerate")
    sliced = PersonBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2), score=crop_box.score)
    return frame[y1:y2, x1:x2], sliced


def pose_quality_flags(
    scores: np.ndarray,
    crop_boxes: Sequence[PersonBox],
    frame_width: int,
    frame_height: int,
) -> list[str]:
    """Return missing_joints, low_confidence, and cropped_body when they apply."""
    score_arr = np.asarray(scores, dtype=np.float64)
    flags: list[str] = []
    if score_arr.size == 0 or np.any(score_arr < DEFAULT_THRESHOLDS.min_joint_score):
        flags.append("missing_joints")
    if score_arr.size == 0 or float(np.mean(score_arr)) < DEFAULT_THRESHOLDS.min_mean_confidence:
        flags.append("low_confidence")
    if any(_crop_touches_frame_edge(box, frame_width, frame_height) for box in crop_boxes):
        flags.append("cropped_body")
    return flags


def load_rtmw3d(
    model_root: str | Path | None = None,
    device: str | None = None,
) -> object:
    """Load local RTMW3D-X ONNX weights. Does not download missing files."""
    weights = pose_weights_path(model_root)
    if not weights.is_file():
        raise FileNotFoundError(f"missing RTMW3D-X weights: {weights}")
    from rtmlib import RTMPose3d

    return RTMPose3d(
        onnx_model=str(weights.resolve()),
        model_input_size=POSE_INPUT_SIZE,
        backend="onnxruntime",
        device=resolve_pose_device(device),
    )


def estimate_crop_pose(
    model: object,
    crop_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run RTMW3D-X on one crop and return COCO-17 3D, crop-local 2D, and scores."""
    keypoints_3d, scores, _simcc, keypoints_2d = model(crop_bgr)
    mapped_3d, mapped_scores = select_coco17(
        np.asarray(keypoints_3d)[:1],
        np.asarray(scores)[:1],
    )
    mapped_2d, _ = select_coco17(np.asarray(keypoints_2d)[:1], np.asarray(scores)[:1])
    return mapped_3d[0], mapped_2d[0], mapped_scores[0]


def extract_pose_in_roi(
    frames: Sequence[np.ndarray] | Iterable[np.ndarray],
    crop_boxes: Sequence[PersonBox],
    estimator: PoseEstimator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run pose only inside each crop and map 2D joints back to the full frame."""
    if isinstance(frames, Sequence) and not isinstance(frames, (str, bytes)):
        if len(frames) != len(crop_boxes):
            raise ValueError("frames and crop_boxes must have the same length")
        if not frames:
            raise ValueError("frames must include at least one frame")

    keypoints_3d: list[np.ndarray] = []
    keypoints_2d: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    for frame, crop_box in zip(frames, crop_boxes, strict=False):
        roi, sliced = crop_frame(frame, crop_box)
        joints_3d, joints_2d, joint_scores = estimator(roi)
        coco_3d, coco_scores = select_coco17(joints_3d[None, ...], joint_scores[None, ...])
        coco_2d, _ = select_coco17(joints_2d[None, ...], joint_scores[None, ...])
        frame_2d = map_crop_keypoints_to_frame(coco_2d, sliced)
        keypoints_3d.append(coco_3d[0])
        keypoints_2d.append(frame_2d[0])
        scores.append(coco_scores[0])
    if not keypoints_3d:
        raise ValueError("frames must include at least one frame")
    if len(keypoints_3d) != len(crop_boxes):
        raise ValueError("frames and crop_boxes must have the same length")
    return (
        np.stack(keypoints_3d, axis=0),
        np.stack(keypoints_2d, axis=0),
        np.stack(scores, axis=0),
    )


def save_pose_record(
    shot_id: str,
    keypoints_3d: np.ndarray,
    keypoints_2d: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    *,
    source_type: str,
    fps: float,
    crop_boxes: Sequence[PersonBox],
    frame_width: int,
    frame_height: int,
    player_name: str | None = None,
    camera_notes: str = "",
    model_ids: Mapping[str, str] | None = None,
    model_hashes: Mapping[str, str] | None = None,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
) -> ShotRecord:
    """Smooth joints, stamp quality flags, and catalog a new pose run."""
    ids = {"detector": "", "pose": POSE_MODEL_ID} if model_ids is None else dict(model_ids)
    hashes = {"detector": "", "pose": ""} if model_hashes is None else dict(model_hashes)
    return save_shot(
        shot_id,
        keypoints_3d,
        keypoints_2d,
        scores,
        timestamps,
        source_type=source_type,
        fps=fps,
        player_name=player_name,
        camera_notes=camera_notes,
        model_ids=ids,
        model_hashes=hashes,
        quality_flags=pose_quality_flags(scores, crop_boxes, frame_width, frame_height),
        keypoints_3d_smooth=smooth_joints(keypoints_3d),
        keypoints_2d_smooth=smooth_joints(keypoints_2d),
        processed_root=processed_root,
        catalog_path=catalog_path,
    )


def iter_video_frames(video_path: Path) -> tuple[Iterator[np.ndarray], float]:
    """Yield BGR frames from a video file and return fps."""
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(video_path)
    fps = float(capture.get(cv2.CAP_PROP_FPS))

    def frames() -> Iterator[np.ndarray]:
        decoded = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                decoded += 1
                yield frame
            if decoded == 0:
                raise ValueError(f"video has no frames: {video_path}")
            if fps <= 0.0:
                raise ValueError(f"video fps must be positive: {video_path}")
        finally:
            capture.release()

    return frames(), fps


def probe_video(
    video_path: Path,
    *,
    max_seconds: float | None = None,
) -> tuple[int, float]:
    """Count decoded frames without storing them, optionally enforcing a duration cap."""
    frame_iter, fps = iter_video_frames(video_path)
    count = 0
    with closing(frame_iter):
        for _frame in frame_iter:
            count += 1
            if max_seconds is not None and fps > 0.0 and (float(count) / fps) > max_seconds:
                raise ValueError(source_duration_limit_message(max_seconds))
    if count == 0:
        raise ValueError(f"video has no frames: {video_path}")
    if fps <= 0.0:
        raise ValueError(f"video fps must be positive: {video_path}")
    return count, fps


def inspect_video_timing(
    video_path: Path,
    *,
    max_seconds: float | None = None,
) -> tuple[int, float]:
    """Return fps and frame count from metadata when it is trustworthy."""
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(video_path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        meta_count = int(round(float(capture.get(cv2.CAP_PROP_FRAME_COUNT))))
        width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError(f"video has no frames: {video_path}")
        if fps <= 0.0:
            raise ValueError(f"video fps must be positive: {video_path}")
        trustworthy = meta_count > 0 and width > 0.0 and height > 0.0
        if trustworthy:
            if max_seconds is not None and (float(meta_count) / fps) > max_seconds:
                raise ValueError(source_duration_limit_message(max_seconds))
            return meta_count, fps
    finally:
        capture.release()
    return probe_video(video_path, max_seconds=max_seconds)


def read_video_frames(video_path: Path) -> tuple[list[np.ndarray], float]:
    """Decode BGR frames and fps from a video file."""
    frames, fps = iter_video_frames(video_path)
    return list(frames), fps


def iter_video_frame_range(
    video_path: Path,
    start_frame: int,
    end_frame: int,
) -> Iterator[np.ndarray]:
    """Yield an inclusive frame range, seeking when the landed index is correct."""
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(video_path)
    next_index = 0
    if start_frame > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
        landed = int(round(float(capture.get(cv2.CAP_PROP_POS_FRAMES))))
        if landed == start_frame:
            next_index = start_frame
        else:
            capture.release()
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise FileNotFoundError(video_path)
            next_index = 0

    def frames() -> Iterator[np.ndarray]:
        index = next_index
        try:
            while index < start_frame:
                ok, _frame = capture.read()
                if not ok:
                    return
                index += 1
            while index <= end_frame:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                yield frame
                index += 1
        finally:
            capture.release()

    return frames()


def run_pose_extraction(
    video_path: Path,
    shot_id: str,
    crop_run_id: str,
    *,
    source_type: str,
    processed_root: Path | None = None,
    catalog_path: Path | None = None,
    model_root: str | Path | None = None,
    player_name: str | None = None,
) -> ShotRecord:
    """Extract ROI pose from a video, write overlay, and catalog the shot."""
    sidecar = load_crop_sidecar(shot_id, crop_run_id, processed_root=processed_root)
    frame_count, fps = probe_video(video_path)
    if frame_count != len(sidecar.crop_boxes):
        raise ValueError("video frame count must match crop.json")
    model = load_rtmw3d(model_root)
    weights = pose_weights_path(model_root)

    def estimator(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return estimate_crop_pose(model, crop_bgr)

    pose_frames, _pose_fps = iter_video_frames(video_path)
    with closing(pose_frames):
        keypoints_3d, keypoints_2d, scores = extract_pose_in_roi(
            pose_frames,
            sidecar.crop_boxes,
            estimator,
        )
    timestamps = np.arange(frame_count, dtype=np.float64) / fps
    record = save_pose_record(
        shot_id,
        keypoints_3d,
        keypoints_2d,
        scores,
        timestamps,
        source_type=source_type,
        fps=fps,
        crop_boxes=sidecar.crop_boxes,
        frame_width=sidecar.frame_width,
        frame_height=sidecar.frame_height,
        player_name=player_name,
        model_hashes={"detector": "", "pose": file_sha256(weights)},
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    overlay_joints = record.keypoints_2d_smooth
    if overlay_joints is None:
        overlay_joints = record.keypoints_2d
    _write_pose_overlay(
        video_path,
        record.record_dir / OVERLAY_NAME,
        overlay_joints,
        scores,
        fps,
    )
    return record


def _write_pose_overlay(
    video_path: Path,
    overlay_path: Path,
    overlay_joints: np.ndarray,
    scores: np.ndarray,
    fps: float,
) -> None:
    """Draw and write overlay frames from a streamed decode."""
    import cv2

    writer: cv2.VideoWriter | None = None
    frames, _fps = iter_video_frames(video_path)
    try:
        with closing(frames):
            for index, frame in enumerate(frames):
                overlay = draw_pose_overlay(frame, overlay_joints[index], scores[index])
                if writer is None:
                    height, width = overlay.shape[:2]
                    overlay_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(overlay_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        float(fps),
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"could not open overlay video: {overlay_path}")
                writer.write(np.asarray(overlay, dtype=np.uint8))
    finally:
        if writer is not None:
            writer.release()


def _crop_touches_frame_edge(box: PersonBox, frame_width: int, frame_height: int) -> bool:
    """Return True when the crop sits on a frame edge."""
    return (
        box.x1 <= 0.0
        or box.y1 <= 0.0
        or box.x2 >= float(frame_width)
        or box.y2 >= float(frame_height)
    )
