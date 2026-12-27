"""Streamlit Jumpshot Creator page."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from hoop_vision.app.pipeline import (
    fixture_match_pose_arrays,
    fixture_mode,
    fixture_pose_arrays,
    process_upload,
    resolve_data_roots,
)
from hoop_vision.app.view import (
    coaching_notes,
    composite_card,
    dual_playback_frames,
    fixture_match_result,
    quality_warning,
)
from hoop_vision.match.match import MatchResult


def render_app() -> None:
    """Render upload, progress, composite card, playback, notes, and warnings."""
    st.set_page_config(page_title="HoopVision Jumpshot Creator", layout="wide")
    st.title("HoopVision")
    st.header("Jumpshot Creator")
    uploaded = st.file_uploader("Upload a jumpshot clip", type=["mp4", "mov", "avi", "mkv"])

    if uploaded is not None:
        _process_and_store(uploaded.getvalue(), uploaded.name)

    result = st.session_state.get("upload_result")
    if result is not None:
        _render_result(
            result.match,
            result.quality_flags,
            result.labels,
            result.user_frames,
            result.match_frames,
        )
        return
    if fixture_mode():
        user_pose = fixture_pose_arrays()
        match_pose = fixture_match_pose_arrays()
        user_frames, match_frames = dual_playback_frames(
            user_pose["keypoints_2d"],
            user_pose["scores"],
            match_pose["keypoints_2d"],
            match_pose["scores"],
        )
        _render_result(
            fixture_match_result(),
            ("cropped_body",),
            {"camera_view": "sideline"},
            user_frames,
            match_frames,
        )


def _process_and_store(video_bytes: bytes, filename: str) -> None:
    upload_key = f"{filename}:{len(video_bytes)}"
    if st.session_state.get("upload_key") == upload_key:
        return
    processed_root, catalog_path = resolve_data_roots()
    with st.status("Processing upload", expanded=True) as status:
        progress = st.progress(0)
        progress.progress(35)
        try:
            result = process_upload(
                video_bytes,
                filename,
                processed_root=processed_root,
                catalog_path=catalog_path,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            status.update(label="Upload failed", state="error")
            st.error(str(exc))
            return
        progress.progress(100)
        status.update(label="Upload processed", state="complete")
    st.session_state["upload_key"] = upload_key
    st.session_state["upload_result"] = result


def _render_result(
    match: MatchResult,
    quality_flags: tuple[str, ...],
    labels: dict[str, str],
    user_frames: np.ndarray,
    match_frames: np.ndarray,
) -> None:
    warning = quality_warning(quality_flags, labels)
    if warning is not None:
        st.warning(warning)

    card = composite_card(match)
    st.subheader("Composite card")
    st.markdown(card.base_label)
    st.markdown(card.upper_label)

    st.subheader("Coaching notes")
    st.markdown("\n".join(f"- {note}" for note in coaching_notes(match)))

    st.subheader("Dual playback")
    frames_user = np.asarray(user_frames)
    frames_match = np.asarray(match_frames)
    frame_count = int(frames_user.shape[0])
    frame_index = 0
    if frame_count > 1:
        frame_index = int(st.slider("Playback frame", 0, frame_count - 1, 0))
    left, right = st.columns(2)
    left.image(_rgb_frame(frames_user[frame_index]), caption="You")
    right.image(_rgb_frame(frames_match[frame_index]), caption="Match")


def _rgb_frame(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR overlay frame to RGB for Streamlit."""
    return cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_BGR2RGB)


render_app()
