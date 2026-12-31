"""Flash, pan, and held-highlight filter for AdaptiveDetector camera cuts."""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from scenedetect import AdaptiveDetector, FrameTimecode

_WINDOW_WIDTH = 2
_STATIC_SCENE_MAX_DIFF = 5.0
_MIN_HIGHLIGHT_DIFF = 6.5
_SETTLE_RAW_MAX_DIFF = 80.0
_FLASH_BRIGHTNESS_GAP = 22.0
_FLASH_RESIDUAL_MAX = 50.0
_MIN_VIEW_CHANGE_DIFF = 36.0
_SAME_SHOT_CONTINUATION_MAX = 26.0
_SAME_CAMERA_NCC_MIN = 0.85
_ALIGNED_SAME_SHOT_MAX = 16.0
_SPIKE_RECOVERY_MARGIN = 11.0
_STABLE_SCENE_MAD_DELTA = 1.0
_CONTINUATION_MAX_DIFF = 4.0
_PAN_PROFILE_STABLE_DIFF = 1.0
_REAPPEARED_FRAME_MAX_DIFF = 0.5
_MAX_SCENE_SHIFT = 8
_SHIFT_REF_WIDTH = 64
_FRAME_STD: dict[int, float] = {}


class _PendingScene(NamedTuple):
    """Cached pre-cut analysis frames and pan motion for one pending cut."""

    pre_cut: np.ndarray
    pre_prev: np.ndarray | None
    motion: tuple[int, int]
    pre_cut_index: int


def set_detector_last_cut(detector: AdaptiveDetector, frame_index: int, fps: float) -> None:
    """Write AdaptiveDetector last-cut state used by min_scene_len."""
    if not hasattr(detector, "_last_cut"):
        raise AttributeError("AdaptiveDetector no longer stores last-cut state")
    detector._last_cut = FrameTimecode(frame_index, fps=fps)


def _settle_and_rewind(
    detector: AdaptiveDetector,
    pending_cut: int | None,
    pending_scene: _PendingScene | None,
    recent_frames: dict[int, np.ndarray],
    cuts: list[int],
    *,
    after: int,
    upto: int,
    lookahead: int,
    fps: float,
    held_scene: _PendingScene | None,
    held_drop_cut: int | None,
    held_highlight: int | None,
    held_scan_upto: int,
    continued_new_shot: bool = False,
) -> tuple[
    int | None, _PendingScene | None, _PendingScene | None, int | None, int | None, int, bool
]:
    """Settle a pending cut and rewind AdaptiveDetector when that candidate is dropped."""
    pending_before = pending_cut
    accepted_before = len(cuts)
    pending_cut, pending_scene, continued_new_shot = _settle_pending_cut(
        pending_cut,
        pending_scene,
        recent_frames,
        cuts,
        after=after,
        upto=upto,
        lookahead=lookahead,
        held_scene=held_scene,
        held_drop_cut=held_drop_cut,
        continued_new_shot=continued_new_shot,
    )
    if pending_before is not None and pending_cut is None:
        if len(cuts) == accepted_before:
            rewind_to = cuts[-1] if cuts else 0
            set_detector_last_cut(detector, rewind_to, fps)
            dropped_flash = pending_scene is not None and _dropped_cut_is_flash(
                pending_scene, pending_before, recent_frames
            )
            if dropped_flash or held_scene is None:
                if held_scene is None or pending_scene is not held_scene:
                    held_scene = pending_scene
                    held_drop_cut = pending_before
                    held_highlight = None
                    held_scan_upto = -1
        else:
            set_detector_last_cut(detector, cuts[-1], fps)
            held_scene = None
            held_drop_cut = None
            held_highlight = None
            held_scan_upto = -1
    if (
        pending_cut is None
        and held_scene is not None
        and held_drop_cut is not None
        and held_highlight is None
        and _dropped_cut_is_flash(held_scene, held_drop_cut, recent_frames)
    ):
        highlight = _highlight_after_dropped_flash(
            held_scene,
            held_drop_cut,
            recent_frames,
            upto,
            lookahead,
            after=held_scan_upto,
        )
        held_scan_upto = upto
        if highlight is not None and (not cuts or highlight > cuts[-1]):
            held_highlight = highlight
    elif held_highlight is None:
        held_scan_upto = -1
    if pending_cut is None:
        continued_new_shot = False
    return (
        pending_cut,
        pending_scene,
        held_scene,
        held_drop_cut,
        held_highlight,
        held_scan_upto,
        continued_new_shot,
    )


def _settle_pending_cut(
    pending_cut: int | None,
    pending_scene: _PendingScene | None,
    recent_frames: dict[int, np.ndarray],
    cuts: list[int],
    *,
    after: int,
    upto: int,
    lookahead: int,
    held_scene: _PendingScene | None = None,
    held_drop_cut: int | None = None,
    continued_new_shot: bool = False,
) -> tuple[int | None, _PendingScene | None, bool]:
    """Drop a pending cut that returns to the pre-cut scene; accept it after lookahead."""
    if pending_cut is None:
        return None, None, False
    if pending_scene is None:
        continued_new_shot = False
        pre_cut = recent_frames.get(pending_cut - 1)
        if pre_cut is None:
            _accept_cut(cuts, pending_cut)
            return None, None, False
        pending_scene = _PendingScene(
            pre_cut,
            recent_frames.get(pending_cut - 2),
            _scene_motion(recent_frames, pending_cut - 1),
            pending_cut - 1,
        )
        cut_frame = recent_frames.get(pending_cut)
        pre_spike = _scene_before_flash_prefix(pending_cut, recent_frames)
        if pre_spike is not None:
            pending_scene = pre_spike
            pre_cut = pre_spike.pre_cut
        if cut_frame is not None and _mean_abs_diff(cut_frame, pre_cut) <= _MIN_HIGHLIGHT_DIFF:
            return None, pending_scene, False
        if (
            cut_frame is not None
            and _mean_abs_diff(cut_frame, pre_cut) <= _SAME_SHOT_CONTINUATION_MAX
            and not _highlight_view_changed(cut_frame, pre_cut)
        ):
            return None, pending_scene, False
        if cut_frame is not None and _same_camera_continuation(cut_frame, pre_cut):
            return None, pending_scene, False
        if cut_frame is not None and _aligned_same_shot_return(cut_frame, pre_cut):
            return None, pending_scene, False
        if pre_spike is not None and cut_frame is not None:
            if not _highlight_view_changed(cut_frame, pre_cut):
                return None, pending_scene, False
            if _luma_returned_same_view(cut_frame, pre_cut) and not _post_flash_new_view_holds(
                pending_cut, pre_cut, recent_frames
            ):
                if recent_frames.get(pending_cut + 1) is None:
                    return pending_cut, pending_scene, continued_new_shot
                return None, pending_scene, False
        next_frame = recent_frames.get(pending_cut + 1)
        if (
            cut_frame is not None
            and next_frame is not None
            and _is_luma_spike(pre_cut, cut_frame, next_frame)
            and _luma_returned_same_view(next_frame, pre_cut)
        ):
            return None, pending_scene, False
        if _reuse_held_scene_for_candidate(pending_cut, held_scene, held_drop_cut, lookahead):
            pending_scene = held_scene
            if cut_frame is not None and pending_scene is not None:
                immediate_pre = recent_frames.get(pending_cut - 1)
                if _same_camera_continuation(cut_frame, pending_scene.pre_cut) or (
                    immediate_pre is not None
                    and _same_camera_continuation(cut_frame, immediate_pre)
                ):
                    return None, pending_scene, False
                if not _highlight_view_changed(cut_frame, pending_scene.pre_cut):
                    return None, pending_scene, False
                if _aligned_same_shot_return(cut_frame, pending_scene.pre_cut):
                    return None, pending_scene, False
                pre_spike = _frame_before_recent_spike(
                    pending_cut, pending_scene.pre_cut, recent_frames
                )
                if pre_spike is not None and not _highlight_view_changed(cut_frame, pre_spike):
                    return None, pending_scene, False
    spike_cut = pending_cut
    cut_frame = recent_frames.get(pending_cut)
    if (
        held_scene is not None
        and held_drop_cut is not None
        and pending_scene is held_scene
        and (cut_frame is None or not _highlight_view_changed(cut_frame, pending_scene.pre_cut))
    ):
        spike_cut = held_drop_cut
    first = pending_cut if after < pending_cut else after + 1
    for index in range(first, upto + 1):
        frame = recent_frames.get(index)
        previous = recent_frames.get(index - 1)
        if frame is None:
            continue
        elapsed_from_pre_cut = index - pending_scene.pre_cut_index
        if _returned_to_scene(
            frame,
            previous,
            pending_scene.pre_cut,
            pending_scene.pre_prev,
            pending_scene.motion,
            elapsed_from_pre_cut,
            recent_frames,
            spike_cut,
            index,
        ) and not _candidate_continues_new_shot(
            frame, spike_cut, pending_scene.pre_cut, recent_frames, index
        ):
            return None, pending_scene, False
        immediate_pre = recent_frames.get(pending_cut - 1)
        if (
            pending_cut < index <= pending_cut + 8
            and immediate_pre is not None
            and pending_scene.pre_cut_index != pending_cut - 1
            and _returned_to_immediate_pre_flash_shot(frame, cut_frame, immediate_pre)
        ):
            return None, pending_scene, False
        if index > pending_cut and _still_on_flash_spike(
            frame, spike_cut, pending_scene.pre_cut, recent_frames
        ):
            continue
        continues_candidate = (
            previous is not None
            and index - 1 >= pending_cut
            and _mean_abs_diff(frame, previous) <= _SPIKE_RECOVERY_MARGIN
        )
        if continues_candidate and index > pending_cut:
            continued_new_shot = True
        if (
            index > pending_cut
            and not continues_candidate
            and _flash_spike_exited(frame, spike_cut, pending_scene.pre_cut, recent_frames)
        ):
            spike_frame = recent_frames.get(spike_cut)
            flash_candidate = spike_frame is None or _brightness_driven_flash(
                spike_frame, pending_scene.pre_cut
            )
            near_limit = _SPIKE_RECOVERY_MARGIN + _STATIC_SCENE_MAX_DIFF
            pre_candidate = recent_frames.get(pending_cut - 1)
            exit_near_pre_cut = _mean_abs_diff(frame, pending_scene.pre_cut) <= near_limit or (
                pre_candidate is not None and _mean_abs_diff(frame, pre_candidate) <= near_limit
            )
            if flash_candidate or exit_near_pre_cut:
                if continued_new_shot and not _same_play_residual(frame, pending_scene.pre_cut):
                    continue
                if _candidate_continues_new_shot(
                    frame, spike_cut, pending_scene.pre_cut, recent_frames, index
                ):
                    continue
                return None, pending_scene, False
        elapsed = index - pending_cut
        if elapsed > lookahead or (elapsed >= lookahead and not _flash_exit_frame(frame, previous)):
            _accept_cut(cuts, pending_cut)
            return None, None, False
    return pending_cut, pending_scene, continued_new_shot


def _prune_recent_frames(
    recent_frames: dict[int, np.ndarray],
    index: int,
    pending_cut: int | None,
    lookahead: int,
    min_scene_len: int,
    held_scene: _PendingScene | None = None,
) -> None:
    scene_keep = 2 * min_scene_len
    keep_from = index - (lookahead + scene_keep + _WINDOW_WIDTH + 2)
    if pending_cut is not None:
        keep_from = min(keep_from, pending_cut - scene_keep)
    if held_scene is not None:
        keep_from = min(keep_from, held_scene.pre_cut_index - scene_keep + 1)
    for old in [frame_index for frame_index in recent_frames if frame_index < keep_from]:
        frame = recent_frames.pop(old)
        _FRAME_STD.pop(id(frame), None)


def _mean_abs_diff(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(np.abs(left.astype(np.int16) - right.astype(np.int16))))


def _mean_luma(frame: np.ndarray) -> float:
    return float(np.mean(frame))


def _frame_std(frame: np.ndarray) -> float:
    """Return cached grayscale/BGR std for a buffered analysis frame."""
    key = id(frame)
    cached = _FRAME_STD.get(key)
    if cached is None:
        cached = float(np.std(frame))
        _FRAME_STD[key] = cached
    return cached


def _is_luma_spike(pre_cut: np.ndarray, cut_frame: np.ndarray, later: np.ndarray) -> bool:
    """True when the candidate frame is a brightness spike against both neighbors."""
    cut_luma = _mean_luma(cut_frame)
    pre_luma = _mean_luma(pre_cut)
    later_luma = _mean_luma(later)
    bright = (
        cut_luma >= pre_luma + _SPIKE_RECOVERY_MARGIN
        and cut_luma >= later_luma + _SPIKE_RECOVERY_MARGIN
    )
    dark = (
        cut_luma <= pre_luma - _SPIKE_RECOVERY_MARGIN
        and cut_luma <= later_luma - _SPIKE_RECOVERY_MARGIN
    )
    return bright or dark


def _brightness_compensated_diff(left: np.ndarray, right: np.ndarray) -> float:
    """Return MAD after removing a uniform brightness offset."""
    left_f = left.astype(np.float32)
    right_f = right.astype(np.float32)
    offset = float(np.mean(right_f - left_f))
    return float(np.mean(np.abs((right_f - offset) - left_f)))


def _brightness_driven_flash(frame: np.ndarray, pre_cut: np.ndarray) -> bool:
    """True when a candidate jump is mostly brightness, not a new picture."""
    raw = _mean_abs_diff(frame, pre_cut)
    if raw <= _SPIKE_RECOVERY_MARGIN:
        return False
    compensated = _brightness_compensated_diff(frame, pre_cut)
    if raw - compensated < _FLASH_BRIGHTNESS_GAP:
        return False
    if _frame_std(frame) <= _STATIC_SCENE_MAX_DIFF:
        return True
    return compensated <= _FLASH_RESIDUAL_MAX


def _scene_before_flash_prefix(
    pending_cut: int,
    recent_frames: dict[int, np.ndarray],
) -> _PendingScene | None:
    """Return the scene before a flash prefix when the candidate follows a spike."""
    index = pending_cut - 1
    walked = False
    candidate = recent_frames.get(pending_cut)
    while index > 0:
        frame = recent_frames.get(index)
        previous = recent_frames.get(index - 1)
        if frame is None or previous is None or candidate is None:
            break
        if _brightness_driven_flash(frame, previous) or _is_luma_spike(previous, frame, candidate):
            index -= 1
            walked = True
            continue
        break
    if not walked:
        return None
    pre_cut = recent_frames.get(index)
    if pre_cut is None:
        return None
    return _PendingScene(
        pre_cut,
        recent_frames.get(index - 1),
        _scene_motion(recent_frames, index),
        index,
    )


def _frame_before_recent_spike(
    pending_cut: int,
    pre_cut: np.ndarray,
    recent_frames: dict[int, np.ndarray],
) -> np.ndarray | None:
    """Return the last pre-spike frame before a candidate that follows a flash."""
    for index in range(pending_cut - 1, max(pending_cut - 4, -1), -1):
        frame = recent_frames.get(index)
        if frame is None:
            return None
        if not _brightness_driven_flash(frame, pre_cut) and not _is_luma_spike(
            pre_cut, frame, recent_frames.get(pending_cut, frame)
        ):
            return frame
    return None


def _luma_returned_same_view(frame: np.ndarray, pre_cut: np.ndarray) -> bool:
    """True when luma returns to the pre-cut shot without a sudden camera jump."""
    if (
        abs(_mean_luma(frame) - _mean_luma(pre_cut))
        > _SPIKE_RECOVERY_MARGIN + _STATIC_SCENE_MAX_DIFF
    ):
        return False
    if _mean_abs_diff(frame, pre_cut) > _FLASH_RESIDUAL_MAX:
        return False
    dx, dy, residual = _best_shift(_shift_check_frame(pre_cut), _shift_check_frame(frame))
    sudden_pan = max(abs(dx), abs(dy)) >= 4 and residual <= _STATIC_SCENE_MAX_DIFF
    return not sudden_pan


def _highlight_view_changed(frame: np.ndarray, pre_cut: np.ndarray) -> bool:
    """True when a candidate frame is a new view rather than same-shot drift."""
    raw = _mean_abs_diff(frame, pre_cut)
    if raw <= _MIN_HIGHLIGHT_DIFF:
        return False
    if raw > _MIN_VIEW_CHANGE_DIFF:
        return not _aligned_same_shot_return(frame, pre_cut)
    dx, dy, residual = _best_shift(_shift_check_frame(pre_cut), _shift_check_frame(frame))
    if max(abs(dx), abs(dy)) >= 4 and residual <= _STATIC_SCENE_MAX_DIFF:
        return True
    if raw > _SAME_SHOT_CONTINUATION_MAX and not _same_camera_continuation(frame, pre_cut):
        return not _aligned_same_shot_return(frame, pre_cut)
    return False


def _frame_ncc(left: np.ndarray, right: np.ndarray) -> float:
    """Return grayscale normalized cross-correlation of two analysis frames."""
    left_gray = _gray_frame(left).astype(np.float32)
    right_gray = _gray_frame(right).astype(np.float32)
    left_gray = (left_gray - left_gray.mean()) / (left_gray.std() + 1e-6)
    right_gray = (right_gray - right_gray.mean()) / (right_gray.std() + 1e-6)
    return float(np.mean(left_gray * right_gray))


def _same_camera_continuation(frame: np.ndarray, pre_cut: np.ndarray) -> bool:
    """True when a high-MAD candidate is still the same camera, not a new view."""
    if _brightness_driven_flash(frame, pre_cut):
        return False
    dx, dy, _residual = _best_shift(_shift_check_frame(pre_cut), _shift_check_frame(frame))
    if max(abs(dx), abs(dy)) >= 4:
        return False
    return _frame_ncc(frame, pre_cut) >= _SAME_CAMERA_NCC_MIN


def _aligned_same_shot_return(frame: np.ndarray, pre_cut: np.ndarray) -> bool:
    """True when a small-shift alignment residual shows the same shot, not a new view."""
    dx, dy, residual = _best_shift(_shift_check_frame(pre_cut), _shift_check_frame(frame))
    if max(abs(dx), abs(dy)) >= 4:
        return False
    return residual <= _ALIGNED_SAME_SHOT_MAX


def _shift_check_frame(frame: np.ndarray) -> np.ndarray:
    """Return a small copy so post-flash pan checks stay cheap."""
    width = int(frame.shape[1])
    if width <= _SHIFT_REF_WIDTH:
        return frame
    height = max(1, round(frame.shape[0] * _SHIFT_REF_WIDTH / width))
    return cv2.resize(frame, (_SHIFT_REF_WIDTH, height), interpolation=cv2.INTER_AREA)


def _same_play_residual(frame: np.ndarray, pre_cut: np.ndarray) -> bool:
    """True when frame is the pre-cut shot with a small brightness residual."""
    raw = _mean_abs_diff(frame, pre_cut)
    if raw <= _STATIC_SCENE_MAX_DIFF:
        return True
    if raw > _SPIKE_RECOVERY_MARGIN + _STATIC_SCENE_MAX_DIFF:
        return False
    return _brightness_compensated_diff(frame, pre_cut) <= _STATIC_SCENE_MAX_DIFF


def _same_exposure_shot(frame: np.ndarray, reference: np.ndarray) -> bool:
    """True when frame is the same picture as reference, including exposure settle."""
    raw = _mean_abs_diff(frame, reference)
    if raw <= _STATIC_SCENE_MAX_DIFF:
        return True
    if raw > _SETTLE_RAW_MAX_DIFF:
        return False
    if (
        _frame_std(frame) <= _STATIC_SCENE_MAX_DIFF
        or _frame_std(reference) <= _STATIC_SCENE_MAX_DIFF
    ):
        return False
    return _brightness_compensated_diff(frame, reference) <= _STATIC_SCENE_MAX_DIFF


def _continues_candidate_shot(
    frame: np.ndarray,
    pending_cut: int,
    recent_frames: dict[int, np.ndarray],
    frame_index: int,
) -> bool:
    """True when frame still belongs to the candidate shot, including luma settle."""
    for index in range(frame_index - 1, pending_cut - 1, -1):
        earlier = recent_frames.get(index)
        if earlier is not None and _same_exposure_shot(frame, earlier):
            return True
    return False


def _candidate_continues_new_shot(
    frame: np.ndarray,
    pending_cut: int,
    pre_cut: np.ndarray,
    recent_frames: dict[int, np.ndarray],
    frame_index: int,
) -> bool:
    """True when a real new-shot candidate is still on screen after exposure settle."""
    candidate = recent_frames.get(pending_cut)
    if candidate is None or _mean_abs_diff(candidate, pre_cut) <= _SPIKE_RECOVERY_MARGIN:
        return False
    return _continues_candidate_shot(frame, pending_cut, recent_frames, frame_index)


def _aligned_same_play_residual(pre_cut: np.ndarray, frame: np.ndarray, dx: int, dy: int) -> bool:
    """True when a pan-aligned frame is the pre-cut shot plus a brightness residual."""
    overlap = _shift_overlap(pre_cut, frame, dx, dy)
    if overlap is None:
        return False
    return _same_play_residual(overlap[1], overlap[0])


def _gray_frame(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _shift_overlap(
    left: np.ndarray, right: np.ndarray, dx: int, dy: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the overlapping crops that align right onto left by dx, dy."""
    height, width = left.shape[:2]
    left_y0, left_y1 = max(0, dy), height + min(0, dy)
    left_x0, left_x1 = max(0, dx), width + min(0, dx)
    right_y0, right_y1 = max(0, -dy), height + min(0, -dy)
    right_x0, right_x1 = max(0, -dx), width + min(0, -dx)
    if left_y1 <= left_y0 or left_x1 <= left_x0:
        return None
    return (
        left[left_y0:left_y1, left_x0:left_x1],
        right[right_y0:right_y1, right_x0:right_x1],
    )


def _shift_residual(left: np.ndarray, right: np.ndarray, dx: int, dy: int) -> float | None:
    """Return BGR overlap MAD after aligning right onto left by dx, dy."""
    overlap = _shift_overlap(left, right, dx, dy)
    if overlap is None:
        return None
    return _mean_abs_diff(overlap[0], overlap[1])


def _max_scene_shift(frame: np.ndarray) -> int:
    """Return the pan search radius scaled to this analysis frame width."""
    width = int(frame.shape[1])
    return max(_MAX_SCENE_SHIFT, round(_MAX_SCENE_SHIFT * width / _SHIFT_REF_WIDTH))


def _best_shift(left: np.ndarray, right: np.ndarray) -> tuple[int, int, float]:
    """Return dx, dy, and overlap MAD that best align right onto left."""
    left_gray = _gray_frame(left)
    right_gray = _gray_frame(right)
    best = (0, 0, _mean_abs_diff(left_gray, right_gray))
    max_shift = _max_scene_shift(left)
    step = 1 if max_shift <= _MAX_SCENE_SHIFT else 2
    best = _search_shifts(left_gray, right_gray, max_shift, step, best)
    if step > 1:
        best = _search_shifts(
            left_gray,
            right_gray,
            max_shift,
            1,
            best,
            center=(best[0], best[1]),
            radius=step,
        )
    return best


def _search_shifts(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    max_shift: int,
    step: int,
    best: tuple[int, int, float],
    *,
    center: tuple[int, int] | None = None,
    radius: int | None = None,
) -> tuple[int, int, float]:
    """Return the lowest-MAD integer shift in a stepped or local window."""
    if center is None:
        dy_values = range(-max_shift, max_shift + 1, step)
        dx_values = range(-max_shift, max_shift + 1, step)
    else:
        span = max_shift if radius is None else radius
        dy_values = range(max(-max_shift, center[1] - span), min(max_shift, center[1] + span) + 1)
        dx_values = range(max(-max_shift, center[0] - span), min(max_shift, center[0] + span) + 1)
    for dy in dy_values:
        for dx in dx_values:
            if dx == 0 and dy == 0:
                continue
            overlap = _shift_overlap(left_gray, right_gray, dx, dy)
            if overlap is None:
                continue
            diff = _mean_abs_diff(overlap[0], overlap[1])
            if diff < best[2]:
                best = (dx, dy, diff)
    return best


def _scene_motion(recent_frames: dict[int, np.ndarray], pre_cut_index: int) -> tuple[int, int]:
    """Return the pre-cut pan shift, or (0, 0) when the scene is static."""
    previous = recent_frames.get(pre_cut_index - 1)
    current = recent_frames.get(pre_cut_index)
    if previous is None or current is None:
        return (0, 0)
    dx, dy, residual = _best_shift(previous, current)
    if residual > _STATIC_SCENE_MAX_DIFF or (dx == 0 and dy == 0):
        return (0, 0)
    return (dx, dy)


def _returned_to_scene(
    frame: np.ndarray,
    previous: np.ndarray | None,
    pre_cut: np.ndarray,
    pre_prev: np.ndarray | None,
    pre_motion: tuple[int, int],
    elapsed_from_pre_cut: int,
    recent_frames: dict[int, np.ndarray],
    pending_cut: int,
    frame_index: int,
) -> bool:
    """True when a later frame belongs to the continuing pre-cut shot."""
    if pre_motion == (0, 0):
        if _same_play_residual(frame, pre_cut):
            return True
        return _recovered_from_same_shot_spike(
            frame,
            previous,
            pre_cut,
            pre_prev,
            recent_frames,
            pending_cut,
            frame_index,
        )
    if previous is None:
        return False
    if _mean_abs_diff(previous, frame) > _SPIKE_RECOVERY_MARGIN:
        return _matches_pre_cut_moving_scene(
            frame,
            pre_cut,
            pre_prev,
            pre_motion,
            elapsed_from_pre_cut,
            recent_frames,
            pending_cut,
        )
    residual = _shift_residual(previous, frame, pre_motion[0], pre_motion[1])
    if residual is None or residual > _STATIC_SCENE_MAX_DIFF:
        return False
    return _matches_pre_cut_moving_scene(
        frame,
        pre_cut,
        pre_prev,
        pre_motion,
        elapsed_from_pre_cut,
        recent_frames,
        pending_cut,
    )


def _matches_pre_cut_moving_scene(
    frame: np.ndarray,
    pre_cut: np.ndarray,
    pre_prev: np.ndarray | None,
    pre_motion: tuple[int, int],
    elapsed_from_pre_cut: int,
    recent_frames: dict[int, np.ndarray],
    pending_cut: int,
) -> bool:
    """True when frame continues the pre-cut pan or moving-blob shot."""
    predicted = (
        pre_motion[0] * elapsed_from_pre_cut,
        pre_motion[1] * elapsed_from_pre_cut,
    )
    residual = _shift_residual(pre_cut, frame, predicted[0], predicted[1])
    if residual is not None and residual <= _CONTINUATION_MAX_DIFF:
        return True
    if residual is not None and _aligned_same_play_residual(
        pre_cut, frame, predicted[0], predicted[1]
    ):
        return True
    if residual is None:
        return _drifted_pan_profile_matches(frame, pre_cut, pre_prev, pre_motion)
    return _reappeared_pre_cut_frame(frame, recent_frames, pending_cut)


def _reappeared_pre_cut_frame(
    frame: np.ndarray,
    recent_frames: dict[int, np.ndarray],
    pending_cut: int,
) -> bool:
    """True when a later frame repeats a picture from the pre-cut shot."""
    return any(
        _reappeared_residual_frame(frame, earlier)
        for index, earlier in recent_frames.items()
        if index < pending_cut
    )


def _reappeared_residual_frame(frame: np.ndarray, earlier: np.ndarray) -> bool:
    """True when frame repeats an earlier picture, including a small brightness residual."""
    raw = _mean_abs_diff(frame, earlier)
    if raw <= _REAPPEARED_FRAME_MAX_DIFF:
        return True
    if raw > _SPIKE_RECOVERY_MARGIN + _STATIC_SCENE_MAX_DIFF:
        return False
    return _brightness_compensated_diff(frame, earlier) <= _REAPPEARED_FRAME_MAX_DIFF


def _axis_profile(frame: np.ndarray, motion: tuple[int, int]) -> np.ndarray:
    """Return the mean profile orthogonal to pan motion."""
    axis = 1 if abs(motion[0]) >= abs(motion[1]) else 0
    array = frame.astype(np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    return array.mean(axis=axis)


def _axis_std_profile(frame: np.ndarray, motion: tuple[int, int]) -> np.ndarray:
    """Return the contrast profile orthogonal to pan motion."""
    axis = 1 if abs(motion[0]) >= abs(motion[1]) else 0
    array = frame.astype(np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    return array.std(axis=axis)


def _drifted_pan_profile_matches(
    frame: np.ndarray,
    pre_cut: np.ndarray,
    pre_prev: np.ndarray | None,
    pre_motion: tuple[int, int],
) -> bool:
    """True when a drifted pan frame keeps the pre-cut scene profile."""
    if pre_prev is None:
        return False
    prev_profile = _axis_profile(pre_prev, pre_motion)
    cut_profile = _axis_profile(pre_cut, pre_motion)
    frame_profile = _axis_profile(frame, pre_motion)
    channel_shift = np.mean(np.abs(prev_profile - cut_profile), axis=0)
    stable = channel_shift <= _PAN_PROFILE_STABLE_DIFF
    if np.any(stable):
        diff = float(np.mean(np.abs(cut_profile[:, stable] - frame_profile[:, stable])))
        return diff <= _STATIC_SCENE_MAX_DIFF
    prev_std = _axis_std_profile(pre_prev, pre_motion)
    cut_std = _axis_std_profile(pre_cut, pre_motion)
    frame_std = _axis_std_profile(frame, pre_motion)
    if float(np.mean(np.abs(prev_std - cut_std))) > _PAN_PROFILE_STABLE_DIFF:
        return False
    return float(np.mean(np.abs(cut_std - frame_std))) <= _STATIC_SCENE_MAX_DIFF


def _reuse_held_scene_for_candidate(
    pending_cut: int,
    held_scene: _PendingScene | None,
    held_drop_cut: int | None,
    lookahead: int,
) -> bool:
    """True when a later candidate can still use a recently dropped pre-cut scene."""
    if held_scene is None or held_drop_cut is None:
        return False
    return pending_cut - held_drop_cut <= lookahead + 1


def _expire_held_scene(
    held_scene: _PendingScene | None,
    held_drop_cut: int | None,
    held_highlight: int | None,
    cuts: list[int],
    detector: AdaptiveDetector,
    index: int,
    lookahead: int,
    fps: float,
) -> tuple[_PendingScene | None, int | None, int | None]:
    """Drop a held pre-flash scene once no later candidate can reuse it."""
    if held_drop_cut is None or index - held_drop_cut > lookahead + 1:
        _commit_held_highlight(held_highlight, cuts, detector, fps)
        return None, None, None
    return held_scene, held_drop_cut, held_highlight


def _commit_held_highlight(
    held_highlight: int | None,
    cuts: list[int],
    detector: AdaptiveDetector,
    fps: float,
) -> None:
    """Post-filter recovery of a dropped-flash highlight AdaptiveDetector did not re-emit."""
    if held_highlight is None or (cuts and held_highlight <= cuts[-1]):
        return
    _accept_cut(cuts, held_highlight)
    set_detector_last_cut(detector, held_highlight, fps)


def _accept_cut(cuts: list[int], cut: int) -> None:
    """Append a cut index once, in increasing order."""
    if cuts and cut <= cuts[-1]:
        return
    cuts.append(cut)


def _recovered_from_same_shot_spike(
    frame: np.ndarray,
    previous: np.ndarray | None,
    pre_cut: np.ndarray,
    pre_prev: np.ndarray | None,
    recent_frames: dict[int, np.ndarray],
    pending_cut: int,
    frame_index: int,
) -> bool:
    """True when a spike frame is followed by the continuing pre-cut shot."""
    cut_frame = recent_frames.get(pending_cut)
    if cut_frame is None:
        return False
    cut_diff = _mean_abs_diff(cut_frame, pre_cut)
    if cut_diff <= _STATIC_SCENE_MAX_DIFF:
        return True
    if _mean_abs_diff(frame, cut_frame) <= _STATIC_SCENE_MAX_DIFF:
        return False
    if _candidate_continues_new_shot(frame, pending_cut, pre_cut, recent_frames, frame_index):
        return False
    if _same_play_residual(frame, pre_cut):
        return True
    frame_diff = _mean_abs_diff(frame, pre_cut)
    motion_diff = 0.0 if pre_prev is None else _mean_abs_diff(pre_cut, pre_prev)
    if pre_prev is not None and (
        _is_luma_spike(pre_prev, pre_cut, cut_frame)
        or _brightness_driven_flash(pre_prev, pre_cut)
        or _brightness_driven_flash(pre_cut, pre_prev)
    ):
        motion_diff = 0.0
    allowed = max(_STATIC_SCENE_MAX_DIFF, motion_diff + _SPIKE_RECOVERY_MARGIN)
    if frame_diff + _STATIC_SCENE_MAX_DIFF >= cut_diff:
        return False
    next_frame = recent_frames.get(frame_index + 1)
    if _starts_stable_new_scene(frame, previous, next_frame, pre_cut):
        return False
    if frame_diff <= allowed:
        return True
    if previous is None:
        return False
    continuation = max(_STATIC_SCENE_MAX_DIFF, motion_diff + _STATIC_SCENE_MAX_DIFF)
    return (
        _mean_abs_diff(frame, previous) <= continuation
        and frame_diff <= allowed + _STATIC_SCENE_MAX_DIFF
    )


def _starts_stable_new_scene(
    frame: np.ndarray,
    previous: np.ndarray | None,
    next_frame: np.ndarray | None,
    pre_cut: np.ndarray,
) -> bool:
    """True when this frame starts a held new shot rather than a same-play return."""
    if next_frame is None or previous is None:
        return False
    if _mean_abs_diff(frame, previous) <= _MIN_HIGHLIGHT_DIFF:
        return False
    if _same_play_residual(frame, pre_cut) or _same_play_residual(next_frame, pre_cut):
        return False
    frame_diff = _mean_abs_diff(frame, pre_cut)
    if frame_diff <= _MIN_HIGHLIGHT_DIFF:
        return False
    if _mean_abs_diff(next_frame, frame) > _CONTINUATION_MAX_DIFF:
        return False
    next_diff = _mean_abs_diff(next_frame, pre_cut)
    if next_diff <= _STATIC_SCENE_MAX_DIFF:
        return False
    return abs(next_diff - frame_diff) <= _STABLE_SCENE_MAD_DELTA


def _dropped_cut_is_flash(
    held_scene: _PendingScene,
    held_drop_cut: int,
    recent_frames: dict[int, np.ndarray],
) -> bool:
    """True when the dropped candidate was a brightness spike against the pre-cut shot."""
    cut_frame = recent_frames.get(held_drop_cut)
    if cut_frame is None:
        return False
    if _same_camera_continuation(cut_frame, held_scene.pre_cut):
        return False
    later = None
    for index in sorted(recent_frames):
        if index <= held_drop_cut:
            continue
        frame = recent_frames[index]
        if _mean_abs_diff(frame, cut_frame) <= _SPIKE_RECOVERY_MARGIN:
            continue
        later = frame
        break
    if later is None:
        return _mean_abs_diff(cut_frame, held_scene.pre_cut) > _SPIKE_RECOVERY_MARGIN
    return _is_luma_spike(held_scene.pre_cut, cut_frame, later)


def _still_on_flash_spike(
    frame: np.ndarray,
    pending_cut: int,
    pre_cut: np.ndarray,
    recent_frames: dict[int, np.ndarray],
) -> bool:
    """True when a later frame is still inside a multi-frame flash spike."""
    cut_frame = recent_frames.get(pending_cut)
    if cut_frame is None:
        return False
    if _mean_abs_diff(cut_frame, pre_cut) <= _SPIKE_RECOVERY_MARGIN:
        return False
    if not _brightness_driven_flash(cut_frame, pre_cut):
        return False
    return _mean_abs_diff(frame, cut_frame) <= _SPIKE_RECOVERY_MARGIN


def _returned_to_immediate_pre_flash_shot(
    frame: np.ndarray,
    cut_frame: np.ndarray | None,
    immediate_pre: np.ndarray,
) -> bool:
    """True when a reused held scene hid a flash that returned to the prior frame."""
    if cut_frame is None:
        return False
    return _is_luma_spike(immediate_pre, cut_frame, frame) and (
        _luma_returned_same_view(frame, immediate_pre) or _same_play_residual(frame, immediate_pre)
    )


def _post_flash_new_view_holds(
    pending_cut: int,
    pre_cut: np.ndarray,
    recent_frames: dict[int, np.ndarray],
) -> bool:
    """True when frames after a flash keep a stable new view instead of returning."""
    cut_frame = recent_frames.get(pending_cut)
    if cut_frame is None or not _highlight_view_changed(cut_frame, pre_cut):
        return False
    held = 0
    for index in range(pending_cut + 1, pending_cut + 3):
        frame = recent_frames.get(index)
        if frame is None:
            break
        if _mean_abs_diff(frame, cut_frame) > _SPIKE_RECOVERY_MARGIN:
            return False
        if not _highlight_view_changed(frame, pre_cut):
            return False
        held += 1
    return held >= 1


def _flash_spike_exited(
    frame: np.ndarray,
    pending_cut: int,
    pre_cut: np.ndarray,
    recent_frames: dict[int, np.ndarray],
) -> bool:
    """True when a later frame has left the flash spike."""
    cut_frame = recent_frames.get(pending_cut)
    if cut_frame is None:
        return False
    cut_diff = _mean_abs_diff(cut_frame, pre_cut)
    if cut_diff <= _SPIKE_RECOVERY_MARGIN:
        return False
    if not _is_luma_spike(pre_cut, cut_frame, frame):
        return False
    return _mean_abs_diff(frame, cut_frame) > _SPIKE_RECOVERY_MARGIN


def _new_highlight_after_flash(
    frame: np.ndarray,
    previous: np.ndarray | None,
    next_frame: np.ndarray | None,
    pending_scene: _PendingScene,
    spike_cut: int,
    recent_frames: dict[int, np.ndarray],
) -> bool:
    """True when a post-flash frame starts a new highlight rather than the same play."""
    if _same_play_residual(frame, pending_scene.pre_cut):
        return False
    if _same_camera_continuation(frame, pending_scene.pre_cut):
        return False
    spike_frame = recent_frames.get(spike_cut)
    if previous is not None and spike_frame is not None:
        left_flash = _mean_abs_diff(previous, spike_frame) > _SPIKE_RECOVERY_MARGIN
        left_pre_cut = (
            _mean_abs_diff(previous, pending_scene.pre_cut)
            > _SPIKE_RECOVERY_MARGIN + _STATIC_SCENE_MAX_DIFF
        )
        if left_flash and left_pre_cut:
            return False
    if not _highlight_view_changed(frame, pending_scene.pre_cut):
        return False
    if next_frame is not None and _mean_abs_diff(next_frame, frame) > _SPIKE_RECOVERY_MARGIN:
        return False
    if _starts_stable_new_scene(frame, previous, next_frame, pending_scene.pre_cut):
        return True
    frame_diff = _mean_abs_diff(frame, pending_scene.pre_cut)
    if frame_diff <= _MIN_HIGHLIGHT_DIFF:
        return False
    if previous is not None and spike_frame is not None:
        if _mean_abs_diff(previous, spike_frame) <= _SPIKE_RECOVERY_MARGIN:
            return frame_diff > _SPIKE_RECOVERY_MARGIN * 4.0
        return _mean_abs_diff(frame, previous) > _SPIKE_RECOVERY_MARGIN
    return frame_diff > _SPIKE_RECOVERY_MARGIN * 4.0


def _highlight_after_dropped_flash(
    held_scene: _PendingScene,
    held_drop_cut: int,
    recent_frames: dict[int, np.ndarray],
    upto: int,
    lookahead: int,
    *,
    after: int = -1,
) -> int | None:
    """Return the highlight start after a dropped flash, using buffered frames."""
    limit = min(upto, held_drop_cut + lookahead)
    first = held_drop_cut + 1
    start = first if after < first else min(after, limit)
    for index in range(start, limit + 1):
        frame = recent_frames.get(index)
        previous = recent_frames.get(index - 1)
        if frame is None:
            continue
        if _still_on_flash_spike(frame, held_drop_cut, held_scene.pre_cut, recent_frames):
            continue
        if _returned_to_scene(
            frame,
            previous,
            held_scene.pre_cut,
            held_scene.pre_prev,
            held_scene.motion,
            index - held_scene.pre_cut_index,
            recent_frames,
            held_drop_cut,
            index,
        ):
            continue
        if _new_highlight_after_flash(
            frame,
            previous,
            recent_frames.get(index + 1),
            held_scene,
            held_drop_cut,
            recent_frames,
        ):
            return index
        if _flash_spike_exited(frame, held_drop_cut, held_scene.pre_cut, recent_frames):
            continue
    return None


def _flash_exit_frame(frame: np.ndarray, previous: np.ndarray | None) -> bool:
    """True when this frame is a large jump away from the previous flash frame."""
    if previous is None:
        return False
    return _mean_abs_diff(frame, previous) > _STATIC_SCENE_MAX_DIFF
