"""Scene cuts, attempt windows, OpenCV range cuts, and source duration limits."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from scenedetect import AdaptiveDetector, FrameTimecode

from hoop_vision.ingest.phone import PersonBox
from hoop_vision.library.cut_filter import set_detector_last_cut
from hoop_vision.library.propose import propose_shot_ranges, scan_scene_ranges
from hoop_vision.library.split import (
    MAX_SOURCE_SECONDS,
    attempt_windows,
    cut_video_range,
    remap_click_frame,
    require_source_duration,
    scene_cut_frames,
    scene_ranges,
    source_duration_seconds,
    write_video_frame_range,
)
from hoop_vision.pose.extract import read_video_frames

JOINT_COUNT = 17
FPS = 30.0
PAD = 12  # max(3, round(0.4 * 30))
RIGHT_SHOULDER, RIGHT_WRIST = 6, 10
RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE = 12, 14, 16


MIN_SCENE_FRAMES = 30  # ~1s at FPS
WIDE_FRAME_WIDTH = 320  # above the ~256 px analysis width


def _solid_frames(count: int, value: int, size: int = 16) -> list[np.ndarray]:
    frame = np.full((size, size, 3), value, dtype=np.uint8)
    return [frame.copy() for _ in range(count)]


def _pan_frames(count: int, size: int = 64) -> list[np.ndarray]:
    """Horizontal whip-pan over a static textured field."""
    canvas_width = size + count * 4
    xs = np.linspace(0, 255, canvas_width, dtype=np.uint8)
    canvas = np.zeros((size, canvas_width, 3), dtype=np.uint8)
    canvas[:, :, 0] = xs
    canvas[:, :, 1] = 90
    canvas[:, :, 2] = 180
    canvas[8:24, :, 1] = 200
    frames: list[np.ndarray] = []
    for index in range(count):
        start = index * 4
        frames.append(canvas[:, start : start + size].copy())
    return frames


def _other_pan_frames(count: int, size: int = 64) -> list[np.ndarray]:
    """Horizontal whip-pan over a different textured field at 4 px/frame."""
    canvas_width = size + count * 4
    xs = np.linspace(255, 0, canvas_width, dtype=np.uint8)
    canvas = np.zeros((size, canvas_width, 3), dtype=np.uint8)
    canvas[:, :, 0] = 40
    canvas[:, :, 1] = xs
    canvas[:, :, 2] = 80
    canvas[30:50, :, 2] = 220
    frames: list[np.ndarray] = []
    for index in range(count):
        start = index * 4
        frames.append(canvas[:, start : start + size].copy())
    return frames


def _moving_blob_frames(count: int, size: int = 64) -> list[np.ndarray]:
    """A bright blob translating across a dark court-like background."""
    frames: list[np.ndarray] = []
    for index in range(count):
        frame = np.full((size, size, 3), 28, dtype=np.uint8)
        x = 4 + (index * 2) % max(size - 16, 1)
        y = 10 + (index % 12)
        frame[y : y + 12, x : x + 12] = (20, 180, 240)
        frames.append(frame)
    return frames


def _flicker_frames(count: int, size: int = 32) -> list[np.ndarray]:
    """Brightness flicker on otherwise identical frames."""
    frames: list[np.ndarray] = []
    for index in range(count):
        value = 50 if index % 2 == 0 else 190
        frames.append(np.full((size, size, 3), value, dtype=np.uint8))
    return frames


def _flash_frames(flash_len: int, count: int = 90, size: int = 16) -> list[np.ndarray]:
    """Mid-gray clip with a short full-white flash that returns to the original scene."""
    frames = _solid_frames(count, 128, size=size)
    start = count // 2
    white = np.full((size, size, 3), 255, dtype=np.uint8)
    for index in range(flash_len):
        frames[start + index] = white.copy()
    return frames


def _pan_flash_frames(flash_len: int, count: int = 90) -> list[np.ndarray]:
    """Official whip-pan with a short full-white flash that returns to the pan."""
    frames = _pan_frames(count)
    start = count // 2
    white = np.full_like(frames[0], 255)
    for index in range(flash_len):
        frames[start + index] = white.copy()
    return frames


def _build_court_base(size: int = 64) -> np.ndarray:
    """Shared hardwood, crowd strip, and lane markings for both highlight views."""
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[:, :, 0] = 48
    frame[:, :, 1] = 102
    frame[:, :, 2] = 178
    frame[:14, :, :] = (22, 38, 58)
    frame[44:46, :, 1] = 235
    frame[44:46, :, 2] = 235
    frame[30:58, size // 2 - 1 : size // 2 + 1, 1] = 210
    frame[18:32, 6:14, 0] = 200
    frame[18:32, 6:14, 1] = 130
    frame[18:32, 6:14, 2] = 40
    return frame


def _court_view(
    camera_offset: int,
    player_x: int,
    player_y: int,
    *,
    size: int = 64,
) -> np.ndarray:
    """One broadcast-style court frame: same palette, different camera and player."""
    base = _build_court_base(size)
    wide = np.tile(base, (1, 2, 1))
    start = min(camera_offset, size)
    frame = wide[:, start : start + size].copy()
    py, px = player_y, player_x
    frame[py : py + 12, px : px + 7, 0] = 35
    frame[py : py + 12, px : px + 7, 1] = 70
    frame[py : py + 12, px : px + 7, 2] = 210
    return frame


def _similar_court_frames(
    *,
    count_per_scene: int = MIN_SCENE_FRAMES,
    flash_len: int = 0,
    size: int = 64,
) -> list[np.ndarray]:
    """Two same-arena highlight angles with a hard cut, optional in-scene flash."""
    scene_a = [_court_view(0, 12, 24, size=size) for _ in range(count_per_scene)]
    scene_b = [_court_view(8, 38, 26, size=size) for _ in range(count_per_scene)]
    frames = scene_a + scene_b
    if flash_len > 0:
        flash_start = count_per_scene + count_per_scene // 2
        white = np.full((size, size, 3), 255, dtype=np.uint8)
        for index in range(flash_len):
            frames[flash_start + index] = white.copy()
    return frames


def _moving_similar_court_frames(
    *,
    count_per_scene: int = MIN_SCENE_FRAMES,
    size: int = 64,
) -> list[np.ndarray]:
    """Official similar-court views with 1 px/frame camera motion on both sides."""
    scene_a = [_court_view(index, 12, 24, size=size) for index in range(count_per_scene)]
    scene_b = [_court_view(8 + index, 38, 26, size=size) for index in range(count_per_scene)]
    return scene_a + scene_b


def _continuing_shot_frames(count: int, size: int = 128) -> list[np.ndarray]:
    """Same broadcast play with textured players drifting in mixed directions."""
    textures = [
        np.random.default_rng(seed).integers(20, 230, size=(28, 20, 3), dtype=np.uint8)
        for seed in (2, 3, 4)
    ]
    frames: list[np.ndarray] = []
    for index in range(count):
        frame = _court_view(0, 16, 40, size=size).copy()
        frame[6:34, 2 + index : 22 + index] = textures[0]
        frame[size - 32 : size - 4, size - 22 - index : size - 2 - index] = textures[1]
        x3 = 40 + index // 2
        frame[48:76, x3 : x3 + 20] = textures[2]
        frames.append(frame)
    return frames


def _wide_frames(frames: list[np.ndarray], width: int = WIDE_FRAME_WIDTH) -> list[np.ndarray]:
    """Nearest-neighbor scale frames so analysis downscale has to run."""
    wide: list[np.ndarray] = []
    for frame in frames:
        height, src_width = frame.shape[:2]
        new_height = max(1, round(height * width / src_width))
        wide.append(cv2.resize(frame, (width, new_height), interpolation=cv2.INTER_NEAREST))
    return wide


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


def jumpshot_keypoints_2d(
    frame_count: int = 20,
    dip: int = 4,
    set_frame: int = 10,
    release: int = 14,
) -> np.ndarray:
    """Return a right-side COCO-17 jump-shot clip with known dip, set, and release."""
    joints = np.zeros((frame_count, JOINT_COUNT, 2), dtype=np.float64)
    wrist_y = np.full(frame_count, 95.0)
    knee_flex = np.zeros(frame_count)
    for t in range(frame_count):
        if t <= dip:
            knee_flex[t] = t / max(dip, 1)
            wrist_y[t] = 95.0 - 2.0 * t
        else:
            knee_flex[t] = max(0.0, 1.0 - (t - dip) / 6.0)
        if dip < t <= set_frame:
            span = max(set_frame - dip, 1)
            wrist_y[t] = 85.0 - 50.0 * (t - dip) / span
        elif set_frame < t <= set_frame + 2:
            wrist_y[t] = 40.0
        elif set_frame + 2 < t <= release:
            span = max(release - (set_frame + 2), 1)
            wrist_y[t] = 40.0 - 22.0 * (t - (set_frame + 2)) / span
        elif t > release:
            wrist_y[t] = 18.0 + 6.0 * (t - release)
    knee_flex[dip] = 1.0
    wrist_y[set_frame] = 35.0
    wrist_y[release] = 18.0
    if set_frame + 1 < frame_count:
        wrist_y[set_frame + 1] = 40.0

    for t in range(frame_count):
        joints[t, RIGHT_SHOULDER] = (80.0, 50.0)
        joints[t, RIGHT_HIP] = (72.0, 100.0 + 12.0 * float(knee_flex[t]))
        joints[t, RIGHT_KNEE] = (72.0 + 22.0 * float(knee_flex[t]), 140.0)
        joints[t, RIGHT_ANKLE] = (80.0, 180.0)
        joints[t, RIGHT_WRIST] = (90.0, float(wrist_y[t]))
    return joints


def _two_attempt_track() -> np.ndarray:
    """Two dip-set-release cycles far enough apart that padded windows stay separate."""
    first = jumpshot_keypoints_2d(frame_count=20, dip=4, set_frame=8, release=12)
    gap = np.stack([first[-1]] * 20)
    second = jumpshot_keypoints_2d(frame_count=20, dip=4, set_frame=8, release=12)
    return np.concatenate([first, gap, second], axis=0)


def test_max_source_seconds_is_forty_minutes() -> None:
    assert MAX_SOURCE_SECONDS == 2400


def test_identical_frames_produce_no_cuts() -> None:
    assert scene_cut_frames(_solid_frames(6, 0), fps=FPS) == []


def test_fewer_than_two_frames_produce_no_cuts() -> None:
    assert scene_cut_frames([], fps=FPS) == []
    assert scene_cut_frames(_solid_frames(1, 255), fps=FPS) == []


def test_black_to_white_cut_is_first_frame_of_new_scene() -> None:
    frames = _solid_frames(MIN_SCENE_FRAMES, 0) + _solid_frames(MIN_SCENE_FRAMES, 255)
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


def test_similar_court_hard_cut_returns_highlight_boundary() -> None:
    frames = _similar_court_frames()
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


def test_moving_similar_court_hard_cut_returns_highlight_boundary() -> None:
    frames = _moving_similar_court_frames()
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


@pytest.mark.parametrize("flash_len", [8, 9, 15])
def test_similar_court_flash_cuts_once_at_highlight_not_on_flash(flash_len: int) -> None:
    frames = _similar_court_frames(flash_len=flash_len)
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


def test_scene_cut_frames_matches_list_when_given_an_iterator() -> None:
    frames = _solid_frames(MIN_SCENE_FRAMES, 0) + _solid_frames(MIN_SCENE_FRAMES, 255)
    assert (
        scene_cut_frames(iter(frames), fps=FPS)
        == scene_cut_frames(frames, fps=FPS)
        == [MIN_SCENE_FRAMES]
    )


def test_scene_cut_frames_iterator_with_fewer_than_two_frames() -> None:
    assert scene_cut_frames(iter(()), fps=FPS) == []
    assert scene_cut_frames(iter(_solid_frames(1, 255)), fps=FPS) == []


def test_synthetic_pan_produces_no_cuts() -> None:
    assert scene_cut_frames(_pan_frames(90), fps=FPS) == []


def test_same_velocity_pan_hard_cut_returns_highlight_boundary() -> None:
    frames = _pan_frames(MIN_SCENE_FRAMES) + _other_pan_frames(MIN_SCENE_FRAMES)
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


def test_moving_blob_produces_no_cuts() -> None:
    assert scene_cut_frames(_moving_blob_frames(90), fps=FPS) == []


def test_brightness_flicker_produces_no_cuts() -> None:
    assert scene_cut_frames(_flicker_frames(90), fps=FPS) == []


@pytest.mark.parametrize("flash_len", [1, 2, 3, 5, 8, 9, 15])
def test_camera_flash_produces_no_cuts(flash_len: int) -> None:
    assert scene_cut_frames(_flash_frames(flash_len), fps=FPS) == []


@pytest.mark.parametrize("flash_len", [1, 8, 14, 15, 20])
def test_pan_camera_flash_produces_no_cuts(flash_len: int) -> None:
    assert scene_cut_frames(_pan_flash_frames(flash_len), fps=FPS) == []


def test_wide_black_to_white_cut_is_first_frame_of_new_scene() -> None:
    frames = _wide_frames(_solid_frames(MIN_SCENE_FRAMES, 0) + _solid_frames(MIN_SCENE_FRAMES, 255))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


def test_wide_similar_court_hard_cut_returns_highlight_boundary() -> None:
    frames = _wide_frames(_similar_court_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


def test_wide_moving_similar_court_hard_cut_returns_highlight_boundary() -> None:
    frames = _wide_frames(_moving_similar_court_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


@pytest.mark.parametrize("flash_len", [8, 9, 15])
def test_wide_similar_court_flash_cuts_once_at_highlight_not_on_flash(flash_len: int) -> None:
    frames = _wide_frames(_similar_court_frames(flash_len=flash_len))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


def test_wide_synthetic_pan_produces_no_cuts() -> None:
    frames = _wide_frames(_pan_frames(90))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_wide_same_velocity_pan_hard_cut_returns_highlight_boundary() -> None:
    frames = _wide_frames(_pan_frames(MIN_SCENE_FRAMES) + _other_pan_frames(MIN_SCENE_FRAMES))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [MIN_SCENE_FRAMES]


def test_wide_moving_blob_produces_no_cuts() -> None:
    frames = _wide_frames(_moving_blob_frames(90))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_wide_brightness_flicker_produces_no_cuts() -> None:
    frames = _wide_frames(_flicker_frames(90))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


@pytest.mark.parametrize("flash_len", [1, 2, 3, 5, 8, 9, 15])
def test_wide_camera_flash_produces_no_cuts(flash_len: int) -> None:
    frames = _wide_frames(_flash_frames(flash_len))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


@pytest.mark.parametrize("flash_len", [1, 8, 14, 15, 20])
def test_wide_pan_camera_flash_produces_no_cuts(flash_len: int) -> None:
    frames = _wide_frames(_pan_flash_frames(flash_len))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_continuing_shot_tiny_spike_produces_no_cuts() -> None:
    frames = _continuing_shot_frames(72)
    noise = np.random.default_rng(9).integers(-32, 33, size=frames[36].shape, dtype=np.int16)
    frames[36] = np.clip(frames[36].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    assert scene_cut_frames(frames, fps=FPS) == []


def test_moving_shot_flash_produces_no_cuts_when_frames_drift() -> None:
    frames = _continuing_shot_frames(72)
    frames[36] = np.clip(frames[36].astype(np.int16) + 75, 0, 255).astype(np.uint8)
    assert scene_cut_frames(frames, fps=FPS) == []
    drifted = _continuing_shot_frames(72)
    pre_cut = drifted[35].astype(np.int16)
    later = drifted[38].astype(np.int16)
    assert float(np.mean(np.abs(later - pre_cut))) > 5.0


def test_flash_then_highlight_cut_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_b = [_court_view(8, 38, 26) for _ in range(40)]
    frames = scene_a + [flash] + scene_a[:7] + scene_b
    assert scene_cut_frames(frames, fps=FPS) == [48]


def test_flash_then_moving_similar_court_cut_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_b = [_court_view(8 + i, 38, 26) for i in range(40)]
    frames = scene_a + [flash] + scene_a[:7] + scene_b
    assert scene_cut_frames(frames, fps=FPS) == [48]


def test_moving_flash_then_moving_similar_court_cut_keeps_real_cut() -> None:
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_a = [_court_view(i, 12, 24) for i in range(40)]
    frames = scene_a + [flash] + scene_a[-7:] + [_court_view(8 + i, 38, 26) for i in range(40)]
    assert scene_cut_frames(frames, fps=FPS) == [48]


def test_flash_then_immediate_static_similar_court_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_b = [_court_view(8, 38, 26) for _ in range(40)]
    frames = scene_a + [flash] + scene_b
    assert scene_cut_frames(frames, fps=FPS) == [41]


def test_flash_then_immediate_moving_similar_court_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_b = [_court_view(8 + i, 38, 26) for i in range(40)]
    frames = scene_a + [flash] + scene_b
    assert scene_cut_frames(frames, fps=FPS) == [41]


def test_flash_then_one_return_then_similar_court_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_b = [_court_view(8, 38, 26) for _ in range(40)]
    frames = scene_a + [flash] + scene_a[:1] + scene_b
    assert scene_cut_frames(frames, fps=FPS) == [42]


def test_two_frame_flash_then_similar_court_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_b = [_court_view(8, 38, 26) for _ in range(40)]
    frames = scene_a + [flash, flash] + scene_b
    assert scene_cut_frames(frames, fps=FPS) == [42]


def test_two_frame_flash_then_dark_scene_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    dark = _solid_frames(40, 0, size=64)
    frames = scene_a + [flash, flash] + dark
    assert scene_cut_frames(frames, fps=FPS) == [42]


def test_eight_frame_flash_then_similar_court_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_b = [_court_view(8, 38, 26) for _ in range(40)]
    frames = scene_a + [flash] * 8 + scene_b
    assert scene_cut_frames(frames, fps=FPS) == [48]


def test_one_frame_flash_then_dark_scene_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    dark = _solid_frames(40, 0, size=64)
    frames = scene_a + [flash] + dark
    assert scene_cut_frames(frames, fps=FPS) == [41]


def test_static_court_then_dark_scene_returns_highlight_boundary() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    dark = _solid_frames(40, 0, size=64)
    assert scene_cut_frames(scene_a + dark, fps=FPS) == [40]


def test_moving_flash_then_one_return_then_similar_court_keeps_real_cut() -> None:
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_a = [_court_view(i, 12, 24) for i in range(40)]
    scene_b = [_court_view(8, 38, 26) for _ in range(40)]
    frames = scene_a + [flash] + scene_a[-1:] + scene_b
    assert scene_cut_frames(frames, fps=FPS) == [42]


def test_two_frame_same_play_flash_produces_no_cuts() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    frames = scene_a + [flash, flash] + scene_a
    assert scene_cut_frames(frames, fps=FPS) == []


def test_eight_frame_same_play_flash_produces_no_cuts() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    frames = scene_a + [flash] * 8 + scene_a
    assert scene_cut_frames(frames, fps=FPS) == []


def test_flash_then_similar_court_with_luma_mad_above_gate_keeps_real_cut() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    scene_b_frame = _court_view(8, 38, 26).copy()
    scene_b_frame[:, :, 1] = np.clip(scene_b_frame[:, :, 1].astype(np.int16) + 4, 0, 255).astype(
        np.uint8
    )
    scene_b = [scene_b_frame.copy() for _ in range(40)]
    luma_mad = float(
        np.mean(
            np.abs(
                cv2.cvtColor(scene_a[0], cv2.COLOR_BGR2GRAY).astype(np.int16)
                - cv2.cvtColor(scene_b[0], cv2.COLOR_BGR2GRAY).astype(np.int16)
            )
        )
    )
    assert luma_mad > 3.5
    frames = scene_a + [flash] + scene_b
    assert scene_cut_frames(frames, fps=FPS) == [41]


def _brightness_residual_frames(frames: list[np.ndarray], delta: int) -> list[np.ndarray]:
    return [np.clip(frame.astype(np.int16) + delta, 0, 255).astype(np.uint8) for frame in frames]


def test_static_court_plus_six_brightness_produces_no_cuts() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    plus6 = _brightness_residual_frames(scene_a, 6)
    assert scene_cut_frames(scene_a + plus6, fps=FPS) == []


def test_flash_then_plus_six_same_play_produces_no_cuts() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    plus6 = _brightness_residual_frames(scene_a, 6)
    assert scene_cut_frames(scene_a + [flash] + plus6, fps=FPS) == []


def test_flash_then_plus_eight_same_play_produces_no_cuts() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    plus8 = _brightness_residual_frames(scene_a, 8)
    assert scene_cut_frames(scene_a + [flash] + plus8, fps=FPS) == []


def test_two_frame_flash_then_plus_eight_same_play_produces_no_cuts() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    plus8 = _brightness_residual_frames(scene_a, 8)
    assert scene_cut_frames(scene_a + [flash, flash] + plus8, fps=FPS) == []


def test_eight_frame_flash_then_plus_eight_same_play_produces_no_cuts() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    plus8 = _brightness_residual_frames(scene_a, 8)
    assert scene_cut_frames(scene_a + [flash] * 8 + plus8, fps=FPS) == []


def test_moving_flash_then_plus_eight_same_play_produces_no_cuts() -> None:
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    moving_a = [_court_view(i, 12, 24) for i in range(40)]
    moving_plus8 = _brightness_residual_frames(moving_a, 8)
    assert scene_cut_frames(moving_a + [flash] + moving_plus8, fps=FPS) == []


def test_flash_then_seven_returns_then_plus_eight_produces_no_cuts() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    plus8 = _brightness_residual_frames(scene_a, 8)
    assert scene_cut_frames(scene_a + [flash] + scene_a[:7] + plus8, fps=FPS) == []


def test_static_court_then_inverted_returns_highlight_boundary() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    inverted = [np.clip(255 - scene_a[0], 0, 255).astype(np.uint8) for _ in range(40)]
    assert scene_cut_frames(scene_a + inverted, fps=FPS) == [40]


def test_flash_then_inverted_court_keeps_highlight_start() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    inverted = [np.clip(255 - scene_a[0], 0, 255).astype(np.uint8) for _ in range(40)]
    assert scene_cut_frames(scene_a + [flash] + inverted, fps=FPS) == [41]


def test_static_court_then_bright_returns_highlight_boundary() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    bright = _solid_frames(40, 220, size=64)
    assert scene_cut_frames(scene_a + bright, fps=FPS) == [40]


def test_flash_then_bright_scene_keeps_highlight_start() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    bright = _solid_frames(40, 220, size=64)
    assert scene_cut_frames(scene_a + [flash] + bright, fps=FPS) == [41]


def test_two_frame_flash_then_inverted_court_keeps_highlight_start() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    inverted = [np.clip(255 - scene_a[0], 0, 255).astype(np.uint8) for _ in range(40)]
    assert scene_cut_frames(scene_a + [flash, flash] + inverted, fps=FPS) == [42]


def test_one_frame_same_play_court_flash_produces_no_cuts() -> None:
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert scene_cut_frames(scene_a + [flash] + scene_a, fps=FPS) == []


def _ramp_frame(frame: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(frame.astype(np.int16) + delta, 0, 255).astype(np.uint8)


def _settling_similar_court_frames() -> list[np.ndarray]:
    """Similar-court cut whose next two frames stay high-change while exposure settles."""
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    scene_b = _court_view(8, 38, 26)
    return (
        scene_a
        + [_ramp_frame(scene_b, 70), _ramp_frame(scene_b, 35)]
        + [scene_b.copy() for _ in range(40)]
    )


def _flash_then_closeup_frames() -> list[np.ndarray]:
    """Two-frame brightness flash, then a darker close-up highlight."""
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    close = [_ramp_frame(_court_view(28, 30, 16), -50) for _ in range(40)]
    return scene_a + [_ramp_frame(scene_a[0], 55), _ramp_frame(scene_a[0], 20)] + close


def _recovering_hard_cut_frames() -> list[np.ndarray]:
    """Real cut after a pre-cut luma spike, then later new-shot motion toward pre-cut MAD."""
    scene_a = [_court_view(0, 12, 24) for _ in range(39)]
    preflash = _ramp_frame(scene_a[0], 50)
    scene_b = _court_view(8, 38, 26)
    later = _ramp_frame(scene_b, 50)
    return (
        scene_a
        + [preflash]
        + [scene_b.copy() for _ in range(18)]
        + [later]
        + [scene_b.copy() for _ in range(20)]
    )


def _dark_cut_then_luma_bounce_frames() -> list[np.ndarray]:
    """Darker similar-court cut, then a one-frame luma bounce of the new shot."""
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    dark = _ramp_frame(_court_view(8, 38, 26), -28)
    bounce = _ramp_frame(dark, 30)
    return scene_a + [dark.copy() for _ in range(6)] + [bounce] + [dark.copy() for _ in range(33)]


def _mad_jump_then_pan_frames() -> list[np.ndarray]:
    """Same shot with one consecutive MAD just above 5, then slow pan drift."""
    base = _court_view(0, 12, 24)
    frames = [base.copy() for _ in range(40)]
    frames.append(np.roll(base, 5, axis=1))
    for index in range(1, 50):
        frames.append(np.roll(base, 5 + index // 6, axis=1))
    jump_mad = float(np.mean(np.abs(frames[40].astype(np.int16) - frames[39].astype(np.int16))))
    assert jump_mad > 5.0
    return frames


def _flash_then_same_shot_jump_frames(flash_len: int) -> list[np.ndarray]:
    """Dropped flash, then the same play continuing with consecutive MAD above 5."""
    base = _court_view(0, 12, 24)
    scene_a = [base.copy() for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    after = [np.roll(base, 5 + index // 6, axis=1) for index in range(40)]
    return scene_a + [flash] * flash_len + after


def _half_dark_court() -> np.ndarray:
    """Similar-court view with one half darkened so the cut is content, not a fade."""
    frame = _court_view(8, 38, 26)
    frame[:, : frame.shape[1] // 2] = np.clip(
        frame[:, : frame.shape[1] // 2].astype(np.int16) - 50, 0, 255
    ).astype(np.uint8)
    return frame


def _content_bounce_frame(frame: np.ndarray) -> np.ndarray:
    """Brighten the other half so luma returns without restoring the pre-cut shot."""
    bounced = frame.copy()
    mid = frame.shape[1] // 2
    bounced[:, mid:] = np.clip(bounced[:, mid:].astype(np.int16) + 70, 0, 255).astype(np.uint8)
    return bounced


def _dark_cut_then_content_bounce_frames() -> list[np.ndarray]:
    """Darker similar-court cut, then a one-frame content bounce toward pre-cut luma."""
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    dark = _half_dark_court()
    bounce = _content_bounce_frame(dark)
    return scene_a + [dark.copy() for _ in range(6)] + [bounce] + [dark.copy() for _ in range(33)]


def _flash_return_then_moving_closeup_frames() -> list[np.ndarray]:
    """One-frame flash, one return, then a close-up whose later frames keep moving."""
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    close = _court_view(28, 30, 16)
    close = np.clip(close.astype(np.int16) - 50, 0, 255).astype(np.uint8)
    moving = [np.roll(close, index * 2, axis=1) for index in range(40)]
    return scene_a + [flash, scene_a[0].copy()] + moving


def _flash_then_same_shot_drift_frames() -> list[np.ndarray]:
    """Dropped flash, then the same shot drifting until MAD vs pre-cut sits near 7."""
    base = _court_view(0, 12, 24)
    scene_a = [base.copy() for _ in range(40)]
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    after = [np.roll(base, 6 + index // 3, axis=1) for index in range(40)]
    return scene_a + [flash] + after


def _held_hard_cut_then_same_shot_overlay_frames() -> list[np.ndarray]:
    """Hard cut whose later frames stay similar, then a same-shot overlay candidate."""
    scene_a = [_court_view(0, 12, 24) for _ in range(40)]
    inverted = np.clip(255 - scene_a[0], 0, 255).astype(np.uint8)
    overlay = inverted.copy()
    cv2.putText(overlay, "GS 102", (4, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return scene_a + [inverted.copy() for _ in range(80)] + [overlay.copy() for _ in range(40)]


def _flash_then_under_fifty_similar_court_frames() -> list[np.ndarray]:
    """One-frame flash, then a similar-court cut whose analysis MAD stays under 50."""
    base = _court_view(0, 12, 24)
    scene_b = base[::-1, ::-1].copy()
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    mad = float(np.mean(np.abs(scene_b.astype(np.int16) - base.astype(np.int16))))
    assert mad < 50.0
    return [base.copy() for _ in range(40)] + [flash] + [scene_b.copy() for _ in range(40)]


def _same_shot_mid_mad_frames() -> list[np.ndarray]:
    """Same camera with a scorebug change whose consecutive MAD sits in the 7-17 band."""
    base = _court_view(0, 12, 24)
    changed = base.copy()
    cv2.rectangle(changed, (40, 50), (62, 62), (0, 0, 0), -1)
    cv2.putText(changed, "102", (42, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    mad = float(np.mean(np.abs(changed.astype(np.int16) - base.astype(np.int16))))
    assert 7.0 <= mad <= 17.0
    return [base.copy() for _ in range(40)] + [changed.copy() for _ in range(40)]


def _same_shot_motion_mad_frames() -> list[np.ndarray]:
    """Same camera with player-like motion whose consecutive MAD sits near 21."""
    base = _court_view(0, 12, 24)
    changed = np.clip(base.astype(np.int16) + 21, 0, 255).astype(np.uint8)
    mad = float(np.mean(np.abs(changed.astype(np.int16) - base.astype(np.int16))))
    assert 18.0 < mad < 26.0
    return [base.copy() for _ in range(40)] + [changed.copy() for _ in range(40)]


def _same_camera_overlay_flash_frames() -> list[np.ndarray]:
    """Same camera flash, then a one-frame overlay, then the original shot."""
    base = _court_view(0, 12, 24)
    flash = np.clip(base.astype(np.int16) + 90, 0, 255).astype(np.uint8)
    overlay = np.clip(base.astype(np.int16) + 50, 0, 255).astype(np.uint8)
    overlay[44:58, 2:62] = (0, 220, 220)
    return [base.copy() for _ in range(40)] + [flash, overlay] + [base.copy() for _ in range(40)]


def test_settling_similar_court_cut_keeps_highlight_start() -> None:
    assert scene_cut_frames(_settling_similar_court_frames(), fps=FPS) == [40]


def test_two_frame_flash_then_closeup_keeps_highlight_start() -> None:
    assert scene_cut_frames(_flash_then_closeup_frames(), fps=FPS) == [42]


def test_hard_cut_survives_later_recovery_like_motion() -> None:
    assert scene_cut_frames(_recovering_hard_cut_frames(), fps=FPS) == [40]


def test_dark_similar_court_cut_survives_luma_bounce() -> None:
    assert scene_cut_frames(_dark_cut_then_luma_bounce_frames(), fps=FPS) == [40]


def test_same_shot_mad_just_above_five_produces_no_cuts() -> None:
    assert scene_cut_frames(_mad_jump_then_pan_frames(), fps=FPS) == []


@pytest.mark.parametrize("flash_len", [1, 2])
def test_dropped_flash_then_same_shot_continuation_produces_no_cuts(flash_len: int) -> None:
    assert scene_cut_frames(_flash_then_same_shot_jump_frames(flash_len), fps=FPS) == []


def test_wide_settling_similar_court_cut_keeps_highlight_start() -> None:
    frames = _wide_frames(_settling_similar_court_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [40]


def test_wide_two_frame_flash_then_closeup_keeps_highlight_start() -> None:
    frames = _wide_frames(_flash_then_closeup_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [42]


def test_wide_hard_cut_survives_later_recovery_like_motion() -> None:
    frames = _wide_frames(_recovering_hard_cut_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [40]


def test_wide_dark_similar_court_cut_survives_luma_bounce() -> None:
    frames = _wide_frames(_dark_cut_then_luma_bounce_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [40]


def test_wide_same_shot_mad_just_above_five_produces_no_cuts() -> None:
    frames = _wide_frames(_mad_jump_then_pan_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


@pytest.mark.parametrize("flash_len", [1, 2])
def test_wide_dropped_flash_then_same_shot_continuation_produces_no_cuts(flash_len: int) -> None:
    frames = _wide_frames(_flash_then_same_shot_jump_frames(flash_len))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_dark_similar_court_cut_survives_content_luma_bounce() -> None:
    assert scene_cut_frames(_dark_cut_then_content_bounce_frames(), fps=FPS) == [40]


def test_flash_return_then_moving_closeup_keeps_highlight_start() -> None:
    assert scene_cut_frames(_flash_return_then_moving_closeup_frames(), fps=FPS) == [42]


def test_dropped_flash_then_same_shot_drift_produces_no_cuts() -> None:
    assert scene_cut_frames(_flash_then_same_shot_drift_frames(), fps=FPS) == []


def test_wide_dark_similar_court_cut_survives_content_luma_bounce() -> None:
    frames = _wide_frames(_dark_cut_then_content_bounce_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [40]


def test_wide_flash_return_then_moving_closeup_keeps_highlight_start() -> None:
    frames = _wide_frames(_flash_return_then_moving_closeup_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [42]


def test_wide_dropped_flash_then_same_shot_drift_produces_no_cuts() -> None:
    frames = _wide_frames(_flash_then_same_shot_drift_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_wide_dropped_flash_same_shot_drift_scan_stays_cheap() -> None:
    frames = _wide_frames(_flash_then_same_shot_drift_frames())
    started = time.perf_counter()
    cuts = scene_cut_frames(frames, fps=FPS)
    elapsed = time.perf_counter() - started
    assert cuts == []
    assert elapsed < 6.0


def test_held_hard_cut_survives_later_same_shot_candidate() -> None:
    assert scene_cut_frames(_held_hard_cut_then_same_shot_overlay_frames(), fps=FPS) == [40]


def test_flash_then_similar_court_mad_under_fifty_keeps_real_cut() -> None:
    assert scene_cut_frames(_flash_then_under_fifty_similar_court_frames(), fps=FPS) == [41]


def test_same_shot_mad_in_seven_to_seventeen_produces_no_cuts() -> None:
    assert scene_cut_frames(_same_shot_mid_mad_frames(), fps=FPS) == []


def test_same_shot_motion_mad_near_twenty_one_produces_no_cuts() -> None:
    assert scene_cut_frames(_same_shot_motion_mad_frames(), fps=FPS) == []


def test_same_camera_overlay_flash_produces_no_cuts() -> None:
    assert scene_cut_frames(_same_camera_overlay_flash_frames(), fps=FPS) == []


def test_wide_held_hard_cut_survives_later_same_shot_candidate() -> None:
    frames = _wide_frames(_held_hard_cut_then_same_shot_overlay_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [40]


def test_wide_flash_then_similar_court_mad_under_fifty_keeps_real_cut() -> None:
    frames = _wide_frames(_flash_then_under_fifty_similar_court_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [41]


def test_wide_same_shot_mad_in_seven_to_seventeen_produces_no_cuts() -> None:
    frames = _wide_frames(_same_shot_mid_mad_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_wide_same_shot_motion_mad_near_twenty_one_produces_no_cuts() -> None:
    frames = _wide_frames(_same_shot_motion_mad_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_wide_same_camera_overlay_flash_produces_no_cuts() -> None:
    frames = _wide_frames(_same_camera_overlay_flash_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def _textured_court_frame() -> np.ndarray:
    """Broadcast-like court with grain so same-camera motion can raise MAD."""
    base = _court_view(0, 12, 24)
    grain = np.random.default_rng(11).integers(-20, 21, size=base.shape, dtype=np.int16)
    return np.clip(base.astype(np.int16) + grain, 0, 255).astype(np.uint8)


def _player_motion_court(frame: np.ndarray) -> np.ndarray:
    """Same camera with players shifted a few pixels."""
    moved = frame.copy()
    moved[18:30, 10:16] = frame[18:30, 8:14]
    moved[20:32, 26:34] = frame[20:32, 28:36]
    moved[40:52, 14:22] = frame[40:52, 16:24]
    return moved


def _contrast_stretch(frame: np.ndarray, gain: float) -> np.ndarray:
    return np.clip((frame.astype(np.float32) - 128.0) * gain + 128.0, 0, 255).astype(np.uint8)


def _same_shot_player_motion_mad_above_twenty_six_frames() -> list[np.ndarray]:
    """Same-camera player motion whose consecutive MAD sits above 26."""
    base = _textured_court_frame()
    changed = _contrast_stretch(_player_motion_court(base), 1.6)
    mad = float(np.mean(np.abs(changed.astype(np.int16) - base.astype(np.int16))))
    assert mad > 26.0
    return [base.copy() for _ in range(40)] + [changed.copy() for _ in range(40)]


def _same_shot_player_motion_mad_above_thirty_six_frames() -> list[np.ndarray]:
    """Same-camera player motion whose consecutive MAD sits above 36."""
    base = _textured_court_frame()
    changed = _contrast_stretch(_player_motion_court(base), 1.9)
    mad = float(np.mean(np.abs(changed.astype(np.int16) - base.astype(np.int16))))
    assert mad > 36.0
    return [base.copy() for _ in range(40)] + [changed.copy() for _ in range(40)]


def _similar_court_mad_near_thirty_no_pan_frames() -> list[np.ndarray]:
    """Similar-court hard cut whose analysis MAD stays near 30 with no pan cue."""
    base = _court_view(0, 12, 24)
    other = base.copy()
    other[:, :] = (36, 88, 150)
    other[:14, :] = (18, 28, 70)
    other[20:48, 40:42] = (220, 220, 220)
    other[42:44, :] = (200, 40, 40)
    other[24:36, 8:16] = (30, 60, 210)
    other[8:22, 48:60] = (20, 180, 40)
    other[28:46, 20:40] = (25, 25, 25)
    mad = float(np.mean(np.abs(other.astype(np.int16) - base.astype(np.int16))))
    assert 28.0 <= mad <= 34.0
    return [base.copy() for _ in range(40)] + [other.copy() for _ in range(40)]


def _flash_then_similar_court_mad_near_thirty_no_pan_frames(flash_len: int) -> list[np.ndarray]:
    """White flash of flash_len frames, then the locked no-pan similar-court cut."""
    frames = _similar_court_mad_near_thirty_no_pan_frames()
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    return frames[:40] + [flash.copy() for _ in range(flash_len)] + frames[40:]


def _shift_court_frame(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translate a court frame by a small integer camera move."""
    height, width = frame.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


def _gray_ncc(left: np.ndarray, right: np.ndarray) -> float:
    """Return grayscale normalized cross-correlation of two frames."""
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY).astype(np.float32)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY).astype(np.float32)
    left_gray = (left_gray - left_gray.mean()) / (left_gray.std() + 1e-6)
    right_gray = (right_gray - right_gray.mean()) / (right_gray.std() + 1e-6)
    return float(np.mean(left_gray * right_gray))


def _flash_then_dark_moved_same_shot_return_frames() -> list[np.ndarray]:
    """One-frame flash, then a darker moved same-shot return with MAD near 30."""
    base = _textured_court_frame()
    returned = _contrast_stretch(_shift_court_frame(base, 2, -2), 0.62)
    mad = float(np.mean(np.abs(returned.astype(np.int16) - base.astype(np.int16))))
    ncc = _gray_ncc(base, returned)
    assert 29.0 <= mad <= 33.0
    assert ncc < 0.75
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    return [base.copy() for _ in range(40)] + [flash] + [returned.copy() for _ in range(40)]


def _flash_then_high_mad_same_shot_return_frames(flash_len: int) -> list[np.ndarray]:
    """Flash of flash_len frames, then a darker moved same-shot return with MAD above 36."""
    base = _textured_court_frame()
    returned = _contrast_stretch(_shift_court_frame(base, 2, -2), 0.45)
    mad = float(np.mean(np.abs(returned.astype(np.int16) - base.astype(np.int16))))
    ncc = _gray_ncc(base, returned)
    assert mad > 36.0
    assert ncc < 0.75
    flash = np.full((64, 64, 3), 255, dtype=np.uint8)
    return (
        [base.copy() for _ in range(40)]
        + [flash.copy() for _ in range(flash_len)]
        + [returned.copy() for _ in range(40)]
    )


def _dropped_same_shot_then_hard_cut_frames() -> list[np.ndarray]:
    """Dropped same-shot candidate, then a real hard cut a few frames later."""
    base = _textured_court_frame()
    same_shot = _contrast_stretch(_player_motion_court(base), 1.6)
    highlight = np.clip(255 - base, 0, 255).astype(np.uint8)
    return (
        [base.copy() for _ in range(40)]
        + [same_shot.copy() for _ in range(3)]
        + [highlight.copy() for _ in range(40)]
    )


def _dropped_same_shot_then_continued_motion_frames() -> list[np.ndarray]:
    """Dropped same-shot candidate, then continued same-camera motion a few frames later."""
    base = _textured_court_frame()
    first = _contrast_stretch(_player_motion_court(base), 1.6)
    later = _contrast_stretch(_player_motion_court(base), 1.9)
    return (
        [base.copy() for _ in range(40)]
        + [first.copy() for _ in range(3)]
        + [later.copy() for _ in range(40)]
    )


def test_same_shot_player_motion_mad_above_twenty_six_produces_no_cuts() -> None:
    assert scene_cut_frames(_same_shot_player_motion_mad_above_twenty_six_frames(), fps=FPS) == []


def test_same_shot_player_motion_mad_above_thirty_six_produces_no_cuts() -> None:
    assert scene_cut_frames(_same_shot_player_motion_mad_above_thirty_six_frames(), fps=FPS) == []


def test_similar_court_mad_near_thirty_no_pan_keeps_real_cut() -> None:
    assert scene_cut_frames(_similar_court_mad_near_thirty_no_pan_frames(), fps=FPS) == [40]


@pytest.mark.parametrize("flash_len", [1, 2, 8])
def test_flash_then_similar_court_mad_near_thirty_no_pan_keeps_real_cut(flash_len: int) -> None:
    frames = _flash_then_similar_court_mad_near_thirty_no_pan_frames(flash_len)
    assert scene_cut_frames(frames, fps=FPS) == [40 + flash_len]


def test_dropped_same_shot_candidate_keeps_following_hard_cut() -> None:
    assert scene_cut_frames(_dropped_same_shot_then_hard_cut_frames(), fps=FPS) == [43]


def test_dropped_same_shot_then_continued_motion_produces_no_cuts() -> None:
    assert scene_cut_frames(_dropped_same_shot_then_continued_motion_frames(), fps=FPS) == []


def test_wide_same_shot_player_motion_mad_above_twenty_six_produces_no_cuts() -> None:
    frames = _wide_frames(_same_shot_player_motion_mad_above_twenty_six_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_wide_same_shot_player_motion_mad_above_thirty_six_produces_no_cuts() -> None:
    frames = _wide_frames(_same_shot_player_motion_mad_above_thirty_six_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_wide_similar_court_mad_near_thirty_no_pan_keeps_real_cut() -> None:
    frames = _wide_frames(_similar_court_mad_near_thirty_no_pan_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [40]


@pytest.mark.parametrize("flash_len", [1, 2, 8])
def test_wide_flash_then_similar_court_mad_near_thirty_no_pan_keeps_real_cut(
    flash_len: int,
) -> None:
    frames = _wide_frames(_flash_then_similar_court_mad_near_thirty_no_pan_frames(flash_len))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [40 + flash_len]


def test_wide_dropped_same_shot_candidate_keeps_following_hard_cut() -> None:
    frames = _wide_frames(_dropped_same_shot_then_hard_cut_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == [43]


def test_wide_dropped_same_shot_then_continued_motion_produces_no_cuts() -> None:
    frames = _wide_frames(_dropped_same_shot_then_continued_motion_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_flash_then_dark_moved_same_shot_return_produces_no_cuts() -> None:
    assert scene_cut_frames(_flash_then_dark_moved_same_shot_return_frames(), fps=FPS) == []


def test_wide_flash_then_dark_moved_same_shot_return_produces_no_cuts() -> None:
    frames = _wide_frames(_flash_then_dark_moved_same_shot_return_frames())
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


@pytest.mark.parametrize("flash_len", [1, 2, 8])
def test_flash_then_high_mad_same_shot_return_produces_no_cuts(flash_len: int) -> None:
    assert scene_cut_frames(_flash_then_high_mad_same_shot_return_frames(flash_len), fps=FPS) == []


@pytest.mark.parametrize("flash_len", [1, 2, 8])
def test_wide_flash_then_high_mad_same_shot_return_produces_no_cuts(flash_len: int) -> None:
    frames = _wide_frames(_flash_then_high_mad_same_shot_return_frames(flash_len))
    assert frames[0].shape[1] > 256
    assert scene_cut_frames(frames, fps=FPS) == []


def test_dropped_flash_rewinds_last_cut_and_keeps_similar_court_highlight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rewind restores AdaptiveDetector last-cut after a dropped flash."""
    detector = AdaptiveDetector()
    detector._last_cut = FrameTimecode(40, fps=FPS)
    set_detector_last_cut(detector, 0, FPS)
    assert detector._last_cut is not None
    assert detector._last_cut.frame_num == 0

    class MissingLastCut:
        pass

    with pytest.raises(AttributeError, match="last-cut"):
        set_detector_last_cut(MissingLastCut(), 0, FPS)  # type: ignore[arg-type]

    restored: list[int] = []
    original = set_detector_last_cut

    def spy(detector: AdaptiveDetector, frame_index: int, fps: float) -> None:
        original(detector, frame_index, fps)
        assert detector._last_cut is not None
        restored.append(int(detector._last_cut.frame_num))

    monkeypatch.setattr("hoop_vision.library.cut_filter.set_detector_last_cut", spy)
    frames = _flash_then_similar_court_mad_near_thirty_no_pan_frames(1)
    assert scene_cut_frames(frames, fps=FPS) == [41]
    assert restored, "dropped flash must rewind AdaptiveDetector last-cut state"
    assert 0 in restored, "dropped flash must rewind last-cut to frame 0 before held highlight"


def test_two_cuts_closer_than_min_scene_len_collapse_to_one_scene() -> None:
    short = 10
    frames = _solid_frames(short, 0) + _solid_frames(short, 255) + _solid_frames(short, 0)
    cuts = scene_cut_frames(frames, fps=FPS)
    assert cuts == []
    assert scene_ranges(len(frames), cuts) == [(0, len(frames) - 1)]


def test_scene_ranges_cover_inclusive_spans() -> None:
    assert scene_ranges(10, [4, 7]) == [(0, 3), (4, 6), (7, 9)]
    assert scene_ranges(5, []) == [(0, 4)]
    assert scene_ranges(1, []) == [(0, 0)]
    assert scene_ranges(0, []) == []


def test_two_dip_set_release_cycles_produce_two_windows() -> None:
    track = _two_attempt_track()
    windows = attempt_windows(
        track,
        "right",
        fps=FPS,
        scene_start=0,
        scene_end=track.shape[0] - 1,
    )
    # first: dip 4 / release 12 → [0, 24]; second starts at 40: dip 44 / release 52 → [32, 59]
    assert windows == [(0, 24), (32, 59)]


def test_attempt_windows_are_clamped_to_the_scene() -> None:
    track = jumpshot_keypoints_2d(frame_count=20, dip=4, set_frame=8, release=12)
    windows = attempt_windows(
        track,
        "right",
        fps=FPS,
        scene_start=100,
        scene_end=119,
    )
    assert windows == [(100, 119)]


def test_overlapping_attempt_windows_are_merged() -> None:
    first = jumpshot_keypoints_2d(frame_count=20, dip=4, set_frame=8, release=12)
    second = jumpshot_keypoints_2d(frame_count=20, dip=4, set_frame=8, release=12)
    track = np.concatenate([first, second], axis=0)
    windows = attempt_windows(
        track,
        "right",
        fps=FPS,
        scene_start=0,
        scene_end=track.shape[0] - 1,
    )
    assert windows == [(0, 39)]


def test_no_attempt_returns_empty_windows() -> None:
    standing = np.stack([jumpshot_keypoints_2d()[0]] * 20)
    assert attempt_windows(standing, "right", fps=FPS, scene_start=0, scene_end=19) == []


def test_collapsed_knee_joint_keeps_windows_from_measurable_frames() -> None:
    track = jumpshot_keypoints_2d(frame_count=20, dip=4, set_frame=8, release=12)
    expected = attempt_windows(
        track,
        "right",
        fps=FPS,
        scene_start=0,
        scene_end=19,
    )
    collapsed = track.copy()
    collapsed[10, RIGHT_KNEE] = collapsed[10, RIGHT_HIP]
    windows = attempt_windows(
        collapsed,
        "right",
        fps=FPS,
        scene_start=0,
        scene_end=19,
    )
    assert expected
    assert windows == expected


def test_all_collapsed_knee_joints_return_empty_windows() -> None:
    track = jumpshot_keypoints_2d(frame_count=20, dip=4, set_frame=8, release=12)
    track[:, RIGHT_KNEE] = track[:, RIGHT_HIP]
    assert attempt_windows(track, "right", fps=FPS, scene_start=0, scene_end=19) == []


def test_remap_click_frame_subtracts_range_start() -> None:
    assert remap_click_frame(15, 10, 40) == 5
    assert remap_click_frame(10, 10, 40) == 0
    assert remap_click_frame(40, 10, 40) == 30


def test_remap_click_frame_rejects_click_outside_range() -> None:
    with pytest.raises(ValueError):
        remap_click_frame(9, 10, 40)
    with pytest.raises(ValueError):
        remap_click_frame(41, 10, 40)


def test_cut_video_range_writes_inclusive_frame_count(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    dest = tmp_path / "cut.mp4"
    frames = []
    for index in range(8):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :] = (index * 20, 40, 80)
        frames.append(frame)
    _write_mp4(source, frames)

    written = cut_video_range(source, 2, 5, dest)

    assert written == 4
    cut_frames, _fps = read_video_frames(dest)
    assert len(cut_frames) == 4
    source_frames, _source_fps = read_video_frames(source)
    for cut_frame, source_frame in zip(cut_frames, source_frames[2:6], strict=True):
        assert cut_frame.shape == source_frame.shape


def test_write_video_frame_range_writes_requested_inclusive_frames(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    dest = tmp_path / "cut.mp4"
    frames = []
    for index in range(8):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :] = (index * 20, 40, 80)
        frames.append(frame)
    _write_mp4(source, frames)

    written = write_video_frame_range(source, 30.0, 8, 2, 5, dest)

    assert written == 4
    cut_frames, _fps = read_video_frames(dest)
    assert len(cut_frames) == 4


def _fail_if_read_video_frames(monkeypatch: pytest.MonkeyPatch, *modules: object) -> None:
    def fail_read(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("production path must not call read_video_frames")

    monkeypatch.setattr("hoop_vision.pose.extract.read_video_frames", fail_read)
    for module in modules:
        if hasattr(module, "read_video_frames"):
            monkeypatch.setattr(module, "read_video_frames", fail_read)


def test_cut_video_range_streams_without_loading_all_source_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hoop_vision.library.split as split_mod

    source = tmp_path / "source.mp4"
    dest = tmp_path / "cut.mp4"
    frames = []
    for index in range(8):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :] = (index * 20, 40, 80)
        frames.append(frame)
    _write_mp4(source, frames)
    _fail_if_read_video_frames(monkeypatch, split_mod)

    written = cut_video_range(source, 2, 5, dest)

    assert written == 4
    assert dest.is_file()


def test_cut_video_range_rejects_overlong_source_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.mp4"
    dest = tmp_path / "cut.mp4"
    _write_mp4(source, _solid_frames(4, 30, size=32))
    monkeypatch.setattr("hoop_vision.library.split.MAX_SOURCE_SECONDS", 0.05)

    with pytest.raises(ValueError, match="source video is longer than 0.05 seconds"):
        cut_video_range(source, 0, 1, dest)

    assert not dest.exists()


def test_cut_video_range_rejects_empty_or_out_of_range(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    dest = tmp_path / "cut.mp4"
    _write_mp4(source, _solid_frames(5, 30, size=32))

    with pytest.raises(ValueError):
        cut_video_range(source, 3, 2, dest)
    with pytest.raises(ValueError):
        cut_video_range(source, 0, 5, dest)
    with pytest.raises(ValueError):
        cut_video_range(tmp_path / "missing.mp4", 0, 1, dest)


def test_cut_video_range_falls_back_when_metadata_undercounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.mp4"
    dest = tmp_path / "cut.mp4"
    _write_mp4(source, _solid_frames(8, 30, size=32))

    def undercount(_path: Path, *, max_seconds: float | None = None) -> tuple[int, float]:
        return 4, 30.0

    monkeypatch.setattr("hoop_vision.library.split.inspect_video_timing", undercount)
    written = cut_video_range(source, 5, 7, dest)

    assert written == 3
    cut_frames, _fps = read_video_frames(dest)
    assert len(cut_frames) == 3


def test_source_longer_than_forty_minutes_is_rejected() -> None:
    fps = 30.0
    frame_count = int(MAX_SOURCE_SECONDS * fps) + 1
    assert source_duration_seconds(frame_count, fps) > MAX_SOURCE_SECONDS
    with pytest.raises(ValueError, match="source video is longer than 40 minutes"):
        require_source_duration(frame_count, fps)


def test_source_of_exactly_forty_minutes_is_allowed() -> None:
    fps = 30.0
    frame_count = int(MAX_SOURCE_SECONDS * fps)
    require_source_duration(frame_count, fps)
    assert source_duration_seconds(frame_count, fps) == MAX_SOURCE_SECONDS


class _LockResult:
    def __init__(self, crop_boxes: list[PersonBox]) -> None:
        self.crop_boxes = crop_boxes


def _live_propose_video(tmp_path: Path, frame_count: int = 20) -> Path:
    source = tmp_path / "highlight.mp4"
    _write_mp4(source, _solid_frames(frame_count, 40, size=32))
    return source


def _two_scene_video(tmp_path: Path) -> Path:
    source = tmp_path / "two_scene.mp4"
    frames = _solid_frames(MIN_SCENE_FRAMES, 0) + _solid_frames(MIN_SCENE_FRAMES, 255)
    _write_mp4(source, frames)
    return source


def _scene_frames(frames: object) -> list[np.ndarray]:
    if callable(frames):
        frames = frames()
    if isinstance(frames, list):
        return frames
    return list(frames)  # type: ignore[arg-type]


def _lock_ok(frames: object, *_args: object, **_kwargs: object) -> _LockResult:
    box = PersonBox(0.0, 0.0, 16.0, 16.0)
    decoded = _scene_frames(frames)
    return _LockResult([box] * len(decoded))


def _jumpshot_pose(frames: object, _boxes: list[PersonBox]) -> tuple[np.ndarray, np.ndarray]:
    joints = jumpshot_keypoints_2d(frame_count=len(_scene_frames(frames)))
    scores = np.full((joints.shape[0], JOINT_COUNT), 0.91, dtype=np.float64)
    return joints, scores


def test_live_propose_returns_scene_local_keypoints_and_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _two_scene_video(tmp_path)
    scene_start = MIN_SCENE_FRAMES
    scene_end = MIN_SCENE_FRAMES * 2 - 1
    scene_len = scene_end - scene_start + 1

    result = propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=scene_start + 5,
        scene_start=scene_start,
        scene_end=scene_end,
        lock_scene=_lock_ok,
        pose_scene=_jumpshot_pose,
    )

    expected = jumpshot_keypoints_2d(frame_count=scene_len)
    assert result["scene_start"] == scene_start
    keypoints = result["keypoints_2d"]
    scores = result["scores"]
    assert isinstance(keypoints, list)
    assert isinstance(scores, list)
    assert len(keypoints) == scene_len
    assert len(keypoints[0]) == JOINT_COUNT
    assert len(keypoints[0][0]) == 2
    assert len(scores) == scene_len
    assert len(scores[0]) == JOINT_COUNT
    assert keypoints[4][RIGHT_WRIST] == [
        float(expected[4, RIGHT_WRIST, 0]),
        float(expected[4, RIGHT_WRIST, 1]),
    ]
    assert scores[0][0] == 0.91
    assert "ranges" in result
    assert result["frame_count"] == MIN_SCENE_FRAMES * 2


def test_propose_pose_failure_returns_empty_pose_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _live_propose_video(tmp_path)

    def pose_fail(_frames: object, _boxes: list[PersonBox]) -> tuple[np.ndarray, np.ndarray]:
        raise ValueError("frames and crop_boxes must have the same length")

    result = propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=4,
        scene_start=0,
        scene_end=19,
        lock_scene=_lock_ok,
        pose_scene=pose_fail,
    )
    assert result["ranges"] == []
    assert result["scene_start"] == 0
    assert result["keypoints_2d"] == []
    assert result["scores"] == []
    assert result["frame_count"] == 20
    assert result["fps"] == 30.0


def test_propose_lock_failure_returns_empty_pose_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _live_propose_video(tmp_path)

    def lock_fail(*_args: object, **_kwargs: object) -> _LockResult:
        raise ValueError("click missed every person box")

    result = propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=4,
        scene_start=0,
        scene_end=19,
        lock_scene=lock_fail,
        pose_scene=_jumpshot_pose,
    )
    assert result["ranges"] == []
    assert result["scene_start"] == 0
    assert result["keypoints_2d"] == []
    assert result["scores"] == []


def test_propose_skips_scene_when_lock_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _live_propose_video(tmp_path)

    def lock_fail(*_args: object, **_kwargs: object) -> _LockResult:
        raise ValueError("click missed every person box")

    result = propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=4,
        scene_start=0,
        scene_end=19,
        lock_scene=lock_fail,
        pose_scene=_jumpshot_pose,
    )
    assert result["ranges"] == []


def test_propose_skips_scene_when_pose_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _live_propose_video(tmp_path)

    def pose_fail(_frames: object, _boxes: list[PersonBox]) -> tuple[np.ndarray, np.ndarray]:
        raise ValueError("frames and crop_boxes must have the same length")

    result = propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=4,
        scene_start=0,
        scene_end=19,
        lock_scene=_lock_ok,
        pose_scene=pose_fail,
    )
    assert result["ranges"] == []


def test_propose_does_not_swallow_attempt_windows_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _live_propose_video(tmp_path)

    def windows_fail(*_args: object, **_kwargs: object) -> list[tuple[int, int]]:
        raise TypeError("bad joint array")

    monkeypatch.setattr("hoop_vision.library.propose.attempt_windows", windows_fail)
    with pytest.raises(TypeError, match="bad joint array"):
        propose_shot_ranges(
            source,
            source_type="phone",
            shooting_side="right",
            click_xy=(8.0, 8.0),
            click_frame=4,
            scene_start=0,
            scene_end=19,
            lock_scene=_lock_ok,
            pose_scene=_jumpshot_pose,
        )


def test_propose_shot_ranges_streams_without_loading_all_source_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hoop_vision.library.propose as propose_mod

    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _live_propose_video(tmp_path)
    _fail_if_read_video_frames(monkeypatch, propose_mod)

    result = propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=4,
        scene_start=0,
        scene_end=19,
        lock_scene=_lock_ok,
        pose_scene=_jumpshot_pose,
    )

    assert result["frame_count"] == 20
    assert result["fps"] == 30.0
    assert "ranges" in result


def test_scan_scene_ranges_returns_two_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _two_scene_video(tmp_path)
    result = scan_scene_ranges(source)
    assert result["frame_count"] == MIN_SCENE_FRAMES * 2
    assert result["fps"] == 30.0
    assert set(result) == {"frame_count", "fps", "scenes"}
    assert result["scenes"] == [
        {"start_frame": 0, "end_frame": MIN_SCENE_FRAMES - 1},
        {"start_frame": MIN_SCENE_FRAMES, "end_frame": MIN_SCENE_FRAMES * 2 - 1},
    ]


def test_scan_scene_ranges_counts_frames_without_a_prior_full_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _two_scene_video(tmp_path)

    def fail_probe(*_args: object, **_kwargs: object) -> tuple[int, float]:
        raise AssertionError("live camera cuts must count frames in the detector pass")

    monkeypatch.setattr("hoop_vision.library.propose.probe_video", fail_probe)
    result = scan_scene_ranges(source)
    assert result["frame_count"] == MIN_SCENE_FRAMES * 2
    assert result["fps"] == 30.0
    assert result["scenes"] == [
        {"start_frame": 0, "end_frame": MIN_SCENE_FRAMES - 1},
        {"start_frame": MIN_SCENE_FRAMES, "end_frame": MIN_SCENE_FRAMES * 2 - 1},
    ]


def test_fixture_scan_scene_ranges_returns_whole_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    source = _live_propose_video(tmp_path, frame_count=8)
    result = scan_scene_ranges(source)
    assert result["scenes"] == [{"start_frame": 0, "end_frame": 7}]


def test_fixture_scan_scene_ranges_returns_empty_when_too_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    source = _live_propose_video(tmp_path, frame_count=2)
    result = scan_scene_ranges(source)
    assert result["frame_count"] == 2
    assert result["scenes"] == []


def test_propose_shot_ranges_falls_back_when_metadata_undercounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    source = _live_propose_video(tmp_path, frame_count=8)

    def undercount(_path: Path, *, max_seconds: float | None = None) -> tuple[int, float]:
        return 4, 30.0

    monkeypatch.setattr("hoop_vision.library.propose.inspect_video_timing", undercount)
    result = propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=6,
        scene_start=4,
        scene_end=7,
    )
    assert result["frame_count"] == 8
    assert result["scene_start"] == 4
    assert result["ranges"] == [{"start_frame": 4, "end_frame": 7}]


def test_propose_rejects_click_outside_scene(tmp_path: Path) -> None:
    source = _live_propose_video(tmp_path)
    with pytest.raises(ValueError, match="outside the cut range"):
        propose_shot_ranges(
            source,
            source_type="phone",
            shooting_side="right",
            click_xy=(8.0, 8.0),
            click_frame=10,
            scene_start=0,
            scene_end=3,
        )


def test_propose_only_locks_the_requested_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _two_scene_video(tmp_path)
    seen_lengths: list[int] = []

    def lock_second_scene(frames: object, *_args: object, **_kwargs: object) -> _LockResult:
        decoded = _scene_frames(frames)
        seen_lengths.append(len(decoded))
        box = PersonBox(0.0, 0.0, 16.0, 16.0)
        return _LockResult([box] * len(decoded))

    propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=MIN_SCENE_FRAMES + 5,
        scene_start=MIN_SCENE_FRAMES,
        scene_end=MIN_SCENE_FRAMES * 2 - 1,
        lock_scene=lock_second_scene,
        pose_scene=lambda frames, _boxes: (
            np.zeros((len(_scene_frames(frames)), JOINT_COUNT, 2), dtype=np.float64),
            np.ones((len(_scene_frames(frames)), JOINT_COUNT), dtype=np.float64),
        ),
    )
    assert seen_lengths == [MIN_SCENE_FRAMES]


def test_fixture_propose_streams_without_loading_all_source_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hoop_vision.library.propose as propose_mod

    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    source = _live_propose_video(tmp_path, frame_count=8)
    _fail_if_read_video_frames(monkeypatch, propose_mod)

    result = propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=2,
        scene_start=0,
        scene_end=7,
    )

    assert result["frame_count"] == 8
    assert result["fps"] == 30.0
    assert result["ranges"] == [{"start_frame": 0, "end_frame": 7}]
    assert result["scene_start"] == 0
    keypoints = result["keypoints_2d"]
    scores = result["scores"]
    assert isinstance(keypoints, list)
    assert isinstance(scores, list)
    assert len(keypoints) == 8
    assert len(keypoints[0]) == JOINT_COUNT
    assert len(scores) == 8
    assert all(np.isfinite(coord) for frame in keypoints for joint in frame for coord in joint)
    assert all(score >= 0.3 for frame in scores for score in frame)


def test_fixture_propose_returns_selected_scene_as_one_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOOP_UI_FIXTURE", "1")
    source = _two_scene_video(tmp_path)
    result = propose_shot_ranges(
        source,
        source_type="phone",
        shooting_side="right",
        click_xy=(8.0, 8.0),
        click_frame=MIN_SCENE_FRAMES + 5,
        scene_start=MIN_SCENE_FRAMES,
        scene_end=MIN_SCENE_FRAMES * 2 - 1,
    )
    assert result["ranges"] == [
        {"start_frame": MIN_SCENE_FRAMES, "end_frame": MIN_SCENE_FRAMES * 2 - 1}
    ]


def test_propose_shot_ranges_loads_models_once_across_two_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hoop_vision.library.propose as propose_mod

    monkeypatch.delenv("HOOP_UI_FIXTURE", raising=False)
    source = _live_propose_video(tmp_path)
    loads = {"detector": 0, "pose": 0}

    def counting_detector(*_args: object, **_kwargs: object) -> object:
        loads["detector"] += 1
        return object()

    def counting_pose(*_args: object, **_kwargs: object) -> object:
        loads["pose"] += 1
        return object()

    def fake_lock(frames: object, *_args: object, **_kwargs: object) -> _LockResult:
        decoded = _scene_frames(frames)
        box = PersonBox(0.0, 0.0, 16.0, 16.0)
        return _LockResult([box] * len(decoded))

    def fake_pose_joints(
        frames: object,
        _boxes: list[PersonBox],
        *,
        pose_model: object | None,
        pose_scene: object | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        decoded = _scene_frames(frames)
        joints = np.zeros((len(decoded), JOINT_COUNT, 2), dtype=np.float64)
        scores = np.full((len(decoded), JOINT_COUNT), 0.91, dtype=np.float64)
        return joints, scores

    propose_mod.reset_find_shots_model_cache()
    try:
        monkeypatch.setattr(propose_mod, "load_basketball_detector", counting_detector)
        monkeypatch.setattr(propose_mod, "load_rtmw3d", counting_pose)
        monkeypatch.setattr(propose_mod, "lock_clip", fake_lock)
        monkeypatch.setattr(propose_mod, "_pose_scene_joints", fake_pose_joints)

        for _ in range(2):
            propose_shot_ranges(
                source,
                source_type="phone",
                shooting_side="right",
                click_xy=(8.0, 8.0),
                click_frame=4,
                scene_start=0,
                scene_end=19,
            )

        assert loads == {"detector": 1, "pose": 1}
    finally:
        propose_mod.reset_find_shots_model_cache()
