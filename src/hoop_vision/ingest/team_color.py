"""Torso LAB color features and two-team clustering on one frame."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.cluster.vq import kmeans2

from hoop_vision.ingest.crop import _clip_to_frame
from hoop_vision.ingest.frames import FrameSource, close_frame_iterator, open_frame_source
from hoop_vision.ingest.phone import PersonBox
from hoop_vision.ingest.tracked import TrackedPerson

TORSO_TOP_FRACTION = 0.15
TORSO_BOTTOM_FRACTION = 0.60
TORSO_SIDE_INSET_FRACTION = 0.12
MIN_PLAYERS_TO_SPLIT = 2
MIN_TEAM_CENTROID_DISTANCE = 20.0
TEAM_SEPARATION_RATIO = 2.0


@dataclass(frozen=True, slots=True)
class TeamColorLabel:
    """Team cluster assignment for one visible player."""

    team_id: int | None


def extract_torso_lab_mean(frame_bgr: np.ndarray, box: PersonBox) -> np.ndarray | None:
    """Return mean LAB color for the torso region inside a person box."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must be HxWx3 BGR")
    frame_height, frame_width = frame_bgr.shape[:2]
    clipped = _clip_to_frame(box, frame_width, frame_height)
    box_h = clipped.y2 - clipped.y1
    box_w = clipped.x2 - clipped.x1
    if box_h <= 0.0 or box_w <= 0.0:
        return None

    y1 = clipped.y1 + TORSO_TOP_FRACTION * box_h
    y2 = clipped.y1 + TORSO_BOTTOM_FRACTION * box_h
    x1 = clipped.x1 + TORSO_SIDE_INSET_FRACTION * box_w
    x2 = clipped.x2 - TORSO_SIDE_INSET_FRACTION * box_w

    ix1 = int(min(max(x1, 0.0), float(frame_width)))
    iy1 = int(min(max(y1, 0.0), float(frame_height)))
    ix2 = int(min(max(x2, 0.0), float(frame_width)))
    iy2 = int(min(max(y2, 0.0), float(frame_height)))
    if ix2 <= ix1 or iy2 <= iy1:
        return None

    patch = frame_bgr[iy1:iy2, ix1:ix2]
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    return np.mean(lab.reshape(-1, 3), axis=0).astype(np.float64)


def label_team_colors_clip(
    frames: FrameSource | Iterable[np.ndarray],
    tracked_frames: Sequence[Sequence[TrackedPerson]],
) -> list[list[TeamColorLabel]]:
    """Label teams on every frame with cluster ids aligned to the first two-team frame."""
    raw_labels, features = _collect_team_color_features(frames, tracked_frames)
    return _align_team_labels(raw_labels, features)


def _collect_team_color_features(
    frames: FrameSource | Iterable[np.ndarray],
    tracked_frames: Sequence[Sequence[TrackedPerson]],
) -> tuple[list[list[TeamColorLabel]], list[list[np.ndarray | None]]]:
    """Return per-frame raw team labels and torso LAB features."""
    if isinstance(frames, Sequence) and not isinstance(frames, (str, bytes)):
        if len(frames) != len(tracked_frames):
            raise ValueError("frames and tracked_frames must have the same length")
    raw_labels: list[list[TeamColorLabel]] = []
    features: list[list[np.ndarray | None]] = []
    frame_iter = open_frame_source(frames)
    tracked_iter = iter(tracked_frames)
    try:
        for frame, tracked in zip(frame_iter, tracked_iter, strict=False):
            boxes = [person.box for person in tracked]
            raw_labels.append(label_team_colors_frame(frame, boxes))
            features.append([extract_torso_lab_mean(frame, box) for box in boxes])
        if next(frame_iter, None) is not None or next(tracked_iter, None) is not None:
            raise ValueError("frames and tracked_frames must have the same length")
    finally:
        close_frame_iterator(frame_iter)
    if len(raw_labels) != len(tracked_frames):
        raise ValueError("frames and tracked_frames must have the same length")
    return raw_labels, features


def label_team_colors_frame(
    frame_bgr: np.ndarray,
    boxes: Sequence[PersonBox],
) -> list[TeamColorLabel]:
    """Cluster visible players into two teams by torso color on one frame."""
    features: list[np.ndarray] = []
    valid_indices: list[int] = []
    for index, box in enumerate(boxes):
        feature = extract_torso_lab_mean(frame_bgr, box)
        if feature is not None:
            features.append(feature)
            valid_indices.append(index)

    labels: list[TeamColorLabel] = [TeamColorLabel(team_id=None) for _ in boxes]
    if not features:
        return labels
    if len(features) < MIN_PLAYERS_TO_SPLIT:
        for index in valid_indices:
            labels[index] = TeamColorLabel(team_id=0)
        return labels

    data = np.vstack(features)
    spread = float(np.max(np.linalg.norm(data - data.mean(axis=0), axis=1)))
    if spread < 1.0:
        for index in valid_indices:
            labels[index] = TeamColorLabel(team_id=0)
        return labels

    centroids, cluster_ids = kmeans2(data, 2, minit="++", seed=0)
    if not _clusters_are_separated(data, centroids, cluster_ids):
        for index in valid_indices:
            labels[index] = TeamColorLabel(team_id=0)
        return labels

    for feature_index, box_index in enumerate(valid_indices):
        labels[box_index] = TeamColorLabel(team_id=int(cluster_ids[feature_index]))
    return labels


def _align_team_labels(
    raw_labels: Sequence[Sequence[TeamColorLabel]],
    features: Sequence[Sequence[np.ndarray | None]],
) -> list[list[TeamColorLabel]]:
    seed_centroids = _seed_team_centroids(raw_labels, features)
    if seed_centroids is None:
        return [list(frame_labels) for frame_labels in raw_labels]

    aligned: list[list[TeamColorLabel]] = []
    for frame_features in features:
        frame_labels: list[TeamColorLabel] = []
        for feature in frame_features:
            if feature is None:
                frame_labels.append(TeamColorLabel(team_id=None))
                continue
            distances = [float(np.linalg.norm(feature - centroid)) for centroid in seed_centroids]
            frame_labels.append(TeamColorLabel(team_id=int(np.argmin(distances))))
        aligned.append(frame_labels)
    return aligned


def _seed_team_centroids(
    raw_labels: Sequence[Sequence[TeamColorLabel]],
    features: Sequence[Sequence[np.ndarray | None]],
) -> tuple[np.ndarray, np.ndarray] | None:
    for frame_labels, frame_features in zip(raw_labels, features, strict=True):
        buckets: dict[int, list[np.ndarray]] = {0: [], 1: []}
        for label, feature in zip(frame_labels, frame_features, strict=True):
            if label.team_id in buckets and feature is not None:
                buckets[label.team_id].append(feature)
        if buckets[0] and buckets[1]:
            return (
                np.mean(np.vstack(buckets[0]), axis=0),
                np.mean(np.vstack(buckets[1]), axis=0),
            )
    return None


def _clusters_are_separated(
    data: np.ndarray,
    centroids: np.ndarray,
    cluster_ids: np.ndarray,
) -> bool:
    """Keep two teams only when the LAB centroids are farther apart than within-team scatter."""
    unique_ids = {int(cluster_id) for cluster_id in np.asarray(cluster_ids).reshape(-1)}
    if len(unique_ids) < 2 or centroids.shape[0] < 2:
        return False
    centroid_distance = float(np.linalg.norm(centroids[0] - centroids[1]))
    if centroid_distance < MIN_TEAM_CENTROID_DISTANCE:
        return False
    within = 0.0
    for cluster_id in range(2):
        members = data[np.asarray(cluster_ids).reshape(-1) == cluster_id]
        if members.size == 0:
            return False
        within = max(
            within, float(np.mean(np.linalg.norm(members - centroids[cluster_id], axis=1)))
        )
    return centroid_distance >= TEAM_SEPARATION_RATIO * within
