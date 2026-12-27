"""Independent Base and Upper motion matching against the NBA library."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from hoop_vision.match.dtw import dtw_distance, dtw_path
from hoop_vision.match.library import LibraryPlayer

BASE_CURVE_KEY = "knee_flexion_curve"
UPPER_CURVE_KEY = "wrist_path_timing"
BASE_SCALAR_KEYS = ("hip_drop", "stance_width", "feet_minus_shoulders")
UPPER_SCALAR_KEYS = ("elbow_flare", "set_point_height", "release_angle")


@dataclass(frozen=True, slots=True)
class CoachingDeltas:
    """Numeric user-minus-library deltas and short coaching strings."""

    hip_drop: float
    stance_width: float
    knee_flexion_mean: float
    elbow_flare: float
    set_point_height: float
    release_angle: float
    wrist_path_mean: float
    coaching: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Closest Base player, closest Upper player, DTW paths, and deltas."""

    base_player_id: str
    upper_player_id: str
    base_distance: float
    upper_distance: float
    base_dtw_path: tuple[tuple[int, int], ...]
    upper_dtw_path: tuple[tuple[int, int], ...]
    deltas: CoachingDeltas


def match_shot(
    user_base: Mapping[str, object],
    user_upper: Mapping[str, object],
    library: Sequence[LibraryPlayer],
) -> MatchResult:
    """Return independent closest Base and Upper library matches plus deltas."""
    if not library:
        raise ValueError("library must contain at least one player")
    base_player, base_distance = _closest_base(user_base, library)
    upper_player, upper_distance = _closest_upper(user_upper, library)
    return MatchResult(
        base_player_id=base_player.player_id,
        upper_player_id=upper_player.player_id,
        base_distance=base_distance,
        upper_distance=upper_distance,
        base_dtw_path=tuple(
            dtw_path(
                _curve_sequence(user_base[BASE_CURVE_KEY]),
                _curve_sequence(base_player.base_features[BASE_CURVE_KEY]),
            )
        ),
        upper_dtw_path=tuple(
            dtw_path(
                _curve_sequence(user_upper[UPPER_CURVE_KEY]),
                _curve_sequence(upper_player.upper_features[UPPER_CURVE_KEY]),
            )
        ),
        deltas=_coaching_deltas(user_base, user_upper, base_player, upper_player),
    )


def _closest_base(
    user_base: Mapping[str, object],
    library: Sequence[LibraryPlayer],
) -> tuple[LibraryPlayer, float]:
    ranked = [
        (
            _motion_distance(user_base, player.base_features, BASE_CURVE_KEY, BASE_SCALAR_KEYS),
            player.player_id,
            player,
        )
        for player in library
    ]
    ranked.sort(key=lambda item: (item[0], item[1]))
    distance, _player_id, player = ranked[0]
    return player, distance


def _closest_upper(
    user_upper: Mapping[str, object],
    library: Sequence[LibraryPlayer],
) -> tuple[LibraryPlayer, float]:
    ranked = [
        (
            _motion_distance(user_upper, player.upper_features, UPPER_CURVE_KEY, UPPER_SCALAR_KEYS),
            player.player_id,
            player,
        )
        for player in library
    ]
    ranked.sort(key=lambda item: (item[0], item[1]))
    distance, _player_id, player = ranked[0]
    return player, distance


def _motion_distance(
    user_features: Mapping[str, object],
    library_features: Mapping[str, object],
    curve_key: str,
    scalar_keys: tuple[str, ...],
) -> float:
    curve_distance = dtw_distance(
        _curve_sequence(user_features[curve_key]),
        _curve_sequence(library_features[curve_key]),
    )
    scalar_distance = sum(
        abs(_scalar(user_features, key) - _scalar(library_features, key)) for key in scalar_keys
    )
    return curve_distance + scalar_distance


def _coaching_deltas(
    user_base: Mapping[str, object],
    user_upper: Mapping[str, object],
    base_player: LibraryPlayer,
    upper_player: LibraryPlayer,
) -> CoachingDeltas:
    hip_drop = _scalar(user_base, "hip_drop") - _scalar(base_player.base_features, "hip_drop")
    stance_width = _scalar(user_base, "stance_width") - _scalar(
        base_player.base_features, "stance_width"
    )
    knee_flexion_mean = _mean_delta(
        user_base[BASE_CURVE_KEY],
        base_player.base_features[BASE_CURVE_KEY],
    )
    elbow_flare = _scalar(user_upper, "elbow_flare") - _scalar(
        upper_player.upper_features, "elbow_flare"
    )
    set_point_height = _scalar(user_upper, "set_point_height") - _scalar(
        upper_player.upper_features, "set_point_height"
    )
    release_angle = _scalar(user_upper, "release_angle") - _scalar(
        upper_player.upper_features, "release_angle"
    )
    wrist_path_mean = _mean_delta(
        user_upper[UPPER_CURVE_KEY],
        upper_player.upper_features[UPPER_CURVE_KEY],
    )
    coaching = (
        _knee_coaching(knee_flexion_mean, base_player.player_id),
        _signed_coaching(
            hip_drop,
            base_player.player_id,
            larger="hip drop is larger than",
            smaller="hip drop is smaller than",
            same="hip drop matches",
        ),
        _signed_coaching(
            stance_width,
            base_player.player_id,
            larger="stance is wider than",
            smaller="stance is narrower than",
            same="stance matches",
        ),
        _signed_coaching(
            elbow_flare,
            upper_player.player_id,
            larger="elbow flare is larger than",
            smaller="elbow flare is smaller than",
            same="elbow flare matches",
        ),
        _signed_coaching(
            set_point_height,
            upper_player.player_id,
            larger="set point is higher than",
            smaller="set point is lower than",
            same="set point matches",
        ),
        _signed_coaching(
            release_angle,
            upper_player.player_id,
            larger="release angle is larger than",
            smaller="release angle is smaller than",
            same="release angle matches",
        ),
        _signed_coaching(
            wrist_path_mean,
            upper_player.player_id,
            larger="wrist path is higher than",
            smaller="wrist path is lower than",
            same="wrist path matches",
        ),
    )
    return CoachingDeltas(
        hip_drop=hip_drop,
        stance_width=stance_width,
        knee_flexion_mean=knee_flexion_mean,
        elbow_flare=elbow_flare,
        set_point_height=set_point_height,
        release_angle=release_angle,
        wrist_path_mean=wrist_path_mean,
        coaching=coaching,
    )


def _curve_sequence(value: object) -> list[float]:
    series = np.asarray(value, dtype=np.float64)
    if series.ndim != 1 or series.shape[0] == 0:
        raise ValueError("curve must be a non-empty 1D series")
    return [float(item) for item in series]


def _scalar(features: Mapping[str, object], key: str) -> float:
    return float(features[key])


def _mean_delta(user_curve: object, library_curve: object) -> float:
    user_series = _curve_sequence(user_curve)
    library_series = _curve_sequence(library_curve)
    user_mean = sum(user_series) / len(user_series)
    library_mean = sum(library_series) / len(library_series)
    return user_mean - library_mean


def _knee_coaching(delta: float, player_id: str) -> str:
    if delta > 0.0:
        return f"knee bend is shallower than {player_id}"
    if delta < 0.0:
        return f"knee bend is deeper than {player_id}"
    return f"knee bend matches {player_id}"


def _signed_coaching(
    delta: float,
    player_id: str,
    *,
    larger: str,
    smaller: str,
    same: str,
) -> str:
    if delta > 0.0:
        return f"{larger} {player_id}"
    if delta < 0.0:
        return f"{smaller} {player_id}"
    return f"{same} {player_id}"
