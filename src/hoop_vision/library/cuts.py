"""AdaptiveDetector camera-cut scan on downscaled analysis frames."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np
from scenedetect import AdaptiveDetector, ContentDetector, FrameTimecode
from scenedetect.scene_manager import compute_downscale_factor

from hoop_vision.library.cut_filter import (
    _FRAME_STD,
    _accept_cut,
    _commit_held_highlight,
    _expire_held_scene,
    _PendingScene,
    _prune_recent_frames,
    _settle_and_rewind,
)

_ADAPTIVE_THRESHOLD = 2.0
_MIN_CONTENT_VAL = 5.0
_WINDOW_WIDTH = 2
_CONTENT_WEIGHTS = ContentDetector.Components(1.0, 1.0, 1.0, 1.0)
_ANALYSIS_KERNEL_SIZE = 7


def scene_cut_frames(frames: Iterable[np.ndarray], *, fps: float) -> list[int]:
    """Return interior cut indices where a new scene starts."""
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    min_scene_len = max(1, round(fps))
    detector = AdaptiveDetector(
        adaptive_threshold=_ADAPTIVE_THRESHOLD,
        min_scene_len=min_scene_len,
        window_width=_WINDOW_WIDTH,
        min_content_val=_MIN_CONTENT_VAL,
        weights=_CONTENT_WEIGHTS,
        kernel_size=_ANALYSIS_KERNEL_SIZE,
    )
    lookahead = _flash_lookahead_frames(min_scene_len)
    cuts: list[int] = []
    recent_frames: dict[int, np.ndarray] = {}
    pending_cut: int | None = None
    pending_scene: _PendingScene | None = None
    continued_new_shot = False
    held_scene: _PendingScene | None = None
    held_drop_cut: int | None = None
    held_highlight: int | None = None
    held_scan_upto = -1
    checked_upto = -1
    _FRAME_STD.clear()
    downscale_factor: float | None = None
    last_timecode: FrameTimecode | None = None
    last_index = -1
    for index, frame in enumerate(frames):
        last_index = index
        if downscale_factor is None:
            downscale_factor = float(compute_downscale_factor(int(np.asarray(frame).shape[1])))
        analysis = _analysis_frame(frame, downscale_factor)
        recent_frames[index] = analysis
        last_timecode = FrameTimecode(index, fps=fps)
        (
            pending_cut,
            pending_scene,
            held_scene,
            held_drop_cut,
            held_highlight,
            held_scan_upto,
            continued_new_shot,
        ) = _settle_and_rewind(
            detector,
            pending_cut,
            pending_scene,
            recent_frames,
            cuts,
            after=checked_upto,
            upto=index,
            lookahead=lookahead,
            fps=fps,
            held_scene=held_scene,
            held_drop_cut=held_drop_cut,
            held_highlight=held_highlight,
            held_scan_upto=held_scan_upto,
            continued_new_shot=continued_new_shot,
        )
        checked_upto = index
        for cut in detector.process_frame(last_timecode, analysis):
            pending_cut = int(cut.frame_num)
            if cuts and pending_cut <= cuts[-1]:
                pending_cut = None
                continued_new_shot = False
                continue
            if held_drop_cut is not None and pending_cut <= held_drop_cut:
                pending_cut = None
                continued_new_shot = False
                continue
            pending_scene = None
            continued_new_shot = False
            checked_upto = pending_cut - 1
            (
                pending_cut,
                pending_scene,
                held_scene,
                held_drop_cut,
                held_highlight,
                held_scan_upto,
                continued_new_shot,
            ) = _settle_and_rewind(
                detector,
                pending_cut,
                pending_scene,
                recent_frames,
                cuts,
                after=checked_upto,
                upto=index,
                lookahead=lookahead,
                fps=fps,
                held_scene=held_scene,
                held_drop_cut=held_drop_cut,
                held_highlight=held_highlight,
                held_scan_upto=held_scan_upto,
                continued_new_shot=continued_new_shot,
            )
            checked_upto = index
        held_scene, held_drop_cut, held_highlight = _expire_held_scene(
            held_scene, held_drop_cut, held_highlight, cuts, detector, index, lookahead, fps
        )
        if held_drop_cut is None:
            held_scan_upto = -1
        _prune_recent_frames(
            recent_frames, index, pending_cut, lookahead, min_scene_len, held_scene
        )
    if last_timecode is not None:
        for cut in detector.post_process(last_timecode):
            pending_cut = int(cut.frame_num)
            if cuts and pending_cut <= cuts[-1]:
                pending_cut = None
                continued_new_shot = False
                continue
            if held_drop_cut is not None and pending_cut <= held_drop_cut:
                pending_cut = None
                continued_new_shot = False
                continue
            pending_scene = None
            continued_new_shot = False
            checked_upto = pending_cut - 1
    (
        pending_cut,
        _pending_scene,
        _held_scene,
        _held_drop_cut,
        held_highlight,
        _held_scan_upto,
        _continued,
    ) = _settle_and_rewind(
        detector,
        pending_cut,
        pending_scene,
        recent_frames,
        cuts,
        after=checked_upto,
        upto=last_index,
        lookahead=lookahead,
        fps=fps,
        held_scene=held_scene,
        held_drop_cut=held_drop_cut,
        held_highlight=held_highlight,
        held_scan_upto=held_scan_upto,
        continued_new_shot=continued_new_shot,
    )
    if pending_cut is not None and (not cuts or pending_cut > cuts[-1]):
        _accept_cut(cuts, pending_cut)
    else:
        _commit_held_highlight(held_highlight, cuts, detector, fps)
    return cuts


def _flash_lookahead_frames(min_scene_len: int) -> int:
    """Return how many frames after a candidate cut to watch for a flash return."""
    return max(0, min_scene_len - 1)


def _analysis_frame(frame: np.ndarray, downscale_factor: float) -> np.ndarray:
    """Return a BGR analysis copy, downscaled when the source is wider than 256 px."""
    bgr = _bgr_frame(frame)
    if downscale_factor <= 1.0:
        return np.array(bgr, copy=True)
    height, width = bgr.shape[:2]
    size = (
        max(1, round(width / downscale_factor)),
        max(1, round(height / downscale_factor)),
    )
    return cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR)


def _bgr_frame(frame: np.ndarray) -> np.ndarray:
    array = np.asarray(frame)
    if array.ndim == 2:
        gray = array if array.dtype == np.uint8 else array.astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if array.dtype != np.uint8:
        return array.astype(np.uint8)
    return array
