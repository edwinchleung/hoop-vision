"""Independent Base and Upper motion matching with DTW."""

from __future__ import annotations

import pytest

from hoop_vision.match.dtw import dtw_distance, dtw_path
from hoop_vision.match.library import LibraryPlayer
from hoop_vision.match.match import MatchResult, match_shot

CURVE_LEN = 32


def _curve(value: float, length: int = CURVE_LEN) -> list[float]:
    return [float(value)] * length


def _base_features(
    *,
    knee: float,
    hip_drop: float,
    stance_width: float,
    feet_minus_shoulders: float,
    height: float = 1.0,
    wingspan: float = 1.0,
) -> dict[str, object]:
    return {
        "knee_flexion_curve": _curve(knee),
        "hip_drop": hip_drop,
        "stance_width": stance_width,
        "feet_vs_shoulders": feet_minus_shoulders,
        "feet_minus_shoulders": feet_minus_shoulders,
        "height": height,
        "wingspan": wingspan,
    }


def _upper_features(
    *,
    elbow_flare: float,
    set_point_height: float,
    release_angle: float,
    wrist: float,
    height: float = 1.0,
    wingspan: float = 1.0,
) -> dict[str, object]:
    return {
        "elbow_flare": elbow_flare,
        "set_point_height": set_point_height,
        "release_angle": release_angle,
        "wrist_path_timing": _curve(wrist),
        "height": height,
        "wingspan": wingspan,
    }


def _player(
    player_id: str,
    player_name: str,
    *,
    knee: float,
    hip_drop: float,
    stance_width: float,
    feet_minus_shoulders: float,
    elbow_flare: float,
    set_point_height: float,
    release_angle: float,
    wrist: float,
    height: float = 1.0,
    wingspan: float = 1.0,
) -> LibraryPlayer:
    return LibraryPlayer(
        player_id=player_id,
        player_name=player_name,
        base_features=_base_features(
            knee=knee,
            hip_drop=hip_drop,
            stance_width=stance_width,
            feet_minus_shoulders=feet_minus_shoulders,
            height=height,
            wingspan=wingspan,
        ),
        upper_features=_upper_features(
            elbow_flare=elbow_flare,
            set_point_height=set_point_height,
            release_angle=release_angle,
            wrist=wrist,
            height=height,
            wingspan=wingspan,
        ),
    )


def _fixture_library() -> list[LibraryPlayer]:
    """Four players with distinct Base and Upper motion signatures."""
    return [
        _player(
            "curry",
            "Stephen Curry",
            knee=140.0,
            hip_drop=0.40,
            stance_width=1.20,
            feet_minus_shoulders=0.20,
            elbow_flare=0.30,
            set_point_height=0.80,
            release_angle=90.0,
            wrist=1.00,
            height=1.88,
            wingspan=1.92,
        ),
        _player(
            "booker",
            "Devin Booker",
            knee=150.0,
            hip_drop=0.20,
            stance_width=1.00,
            feet_minus_shoulders=0.00,
            elbow_flare=0.50,
            set_point_height=1.10,
            release_angle=100.0,
            wrist=1.40,
            height=1.96,
            wingspan=2.01,
        ),
        _player(
            "thompson",
            "Klay Thompson",
            knee=130.0,
            hip_drop=0.60,
            stance_width=1.40,
            feet_minus_shoulders=0.40,
            elbow_flare=0.20,
            set_point_height=0.60,
            release_angle=80.0,
            wrist=0.70,
            height=1.98,
            wingspan=2.03,
        ),
        _player(
            "durant",
            "Kevin Durant",
            knee=160.0,
            hip_drop=0.10,
            stance_width=0.90,
            feet_minus_shoulders=-0.10,
            elbow_flare=0.60,
            set_point_height=1.30,
            release_angle=110.0,
            wrist=1.70,
            height=2.11,
            wingspan=2.29,
        ),
    ]


def _shot_a_base() -> dict[str, object]:
    """Base motion close to Curry, not to the other library players."""
    return _base_features(
        knee=141.0,
        hip_drop=0.41,
        stance_width=1.21,
        feet_minus_shoulders=0.21,
        height=2.11,
        wingspan=2.29,
    )


def _shot_a_upper() -> dict[str, object]:
    """Upper motion close to Booker, not to the other library players."""
    return _upper_features(
        elbow_flare=0.51,
        set_point_height=1.11,
        release_angle=101.0,
        wrist=1.41,
        height=2.11,
        wingspan=2.29,
    )


def _shot_b_base() -> dict[str, object]:
    """Base motion close to Thompson."""
    return _base_features(
        knee=131.0,
        hip_drop=0.61,
        stance_width=1.41,
        feet_minus_shoulders=0.41,
        height=1.88,
        wingspan=1.92,
    )


def _shot_b_upper() -> dict[str, object]:
    """Upper motion close to Durant."""
    return _upper_features(
        elbow_flare=0.61,
        set_point_height=1.31,
        release_angle=111.0,
        wrist=1.71,
        height=1.88,
        wingspan=1.92,
    )


def test_dtw_distance_is_zero_for_identical_sequences() -> None:
    """Identical 1D sequences have DTW distance 0."""
    series = [1.0, 2.0, 3.0, 2.0]
    assert dtw_distance(series, series) == 0.0


def test_dtw_distance_is_positive_for_different_sequences() -> None:
    """Sequences with different values have a positive DTW distance."""
    left = [0.0, 1.0, 2.0, 3.0]
    close = [0.0, 1.0, 2.0, 4.0]
    far = [9.0, 9.0, 9.0, 9.0]
    distance = dtw_distance(left, close)
    assert distance > 0.0
    assert distance < dtw_distance(left, far)


def test_dtw_path_spans_both_sequences() -> None:
    """The DTW path starts at the origin and ends at the last indices."""
    left = [0.0, 1.0, 2.0]
    right = [0.0, 0.5, 1.5, 2.0]
    path = dtw_path(left, right)
    assert path[0] == (0, 0)
    assert path[-1] == (len(left) - 1, len(right) - 1)
    assert all(isinstance(step, tuple) and len(step) == 2 for step in path)


def test_match_shot_picks_independent_base_and_upper_players() -> None:
    """Shot A matches Curry Base and Booker Upper as separate players."""
    result = match_shot(_shot_a_base(), _shot_a_upper(), _fixture_library())

    assert isinstance(result, MatchResult)
    assert result.base_player_id == "curry"
    assert result.upper_player_id == "booker"
    assert result.base_player_id != result.upper_player_id
    assert result.base_distance >= 0.0
    assert result.upper_distance >= 0.0
    assert result.base_dtw_path[0] == (0, 0)
    assert result.upper_dtw_path[0] == (0, 0)
    assert result.base_dtw_path[-1] == (CURVE_LEN - 1, CURVE_LEN - 1)
    assert result.upper_dtw_path[-1] == (CURVE_LEN - 1, CURVE_LEN - 1)


def test_two_fixture_shots_produce_different_composites() -> None:
    """Two user shots with distinct motion match different Base/Upper pairs."""
    library = _fixture_library()
    shot_a = match_shot(_shot_a_base(), _shot_a_upper(), library)
    shot_b = match_shot(_shot_b_base(), _shot_b_upper(), library)

    assert (shot_a.base_player_id, shot_a.upper_player_id) == ("curry", "booker")
    assert (shot_b.base_player_id, shot_b.upper_player_id) == ("thompson", "durant")
    assert (shot_a.base_player_id, shot_a.upper_player_id) != (
        shot_b.base_player_id,
        shot_b.upper_player_id,
    )


def test_match_shot_is_stable_across_reruns() -> None:
    """The same user features and library return equal ids and distances."""
    library = _fixture_library()
    first = match_shot(_shot_a_base(), _shot_a_upper(), library)
    second = match_shot(_shot_a_base(), _shot_a_upper(), library)

    assert first.base_player_id == second.base_player_id
    assert first.upper_player_id == second.upper_player_id
    assert first.base_distance == second.base_distance
    assert first.upper_distance == second.upper_distance
    assert first == second


def test_match_result_includes_structured_coaching_deltas() -> None:
    """Deltas are numeric user-minus-library values plus short coaching strings."""
    result = match_shot(_shot_a_base(), _shot_a_upper(), _fixture_library())
    deltas = result.deltas

    assert deltas.hip_drop == pytest.approx(0.01)
    assert deltas.stance_width == pytest.approx(0.01)
    assert deltas.knee_flexion_mean == pytest.approx(1.0)
    assert deltas.elbow_flare == pytest.approx(0.01)
    assert deltas.set_point_height == pytest.approx(0.01)
    assert deltas.release_angle == pytest.approx(1.0)
    assert deltas.wrist_path_mean == pytest.approx(0.01)
    assert any("shallower" in line and "curry" in line for line in deltas.coaching)
    assert any("booker" in line for line in deltas.coaching)


def test_match_ties_break_by_player_id() -> None:
    """Equal motion distances pick the ascending player_id."""
    shared_base = _base_features(
        knee=145.0,
        hip_drop=0.30,
        stance_width=1.10,
        feet_minus_shoulders=0.10,
    )
    shared_upper = _upper_features(
        elbow_flare=0.40,
        set_point_height=0.95,
        release_angle=95.0,
        wrist=1.20,
    )
    library = [
        _player(
            "zeta",
            "Zeta",
            knee=145.0,
            hip_drop=0.30,
            stance_width=1.10,
            feet_minus_shoulders=0.10,
            elbow_flare=0.40,
            set_point_height=0.95,
            release_angle=95.0,
            wrist=1.20,
        ),
        _player(
            "alpha",
            "Alpha",
            knee=145.0,
            hip_drop=0.30,
            stance_width=1.10,
            feet_minus_shoulders=0.10,
            elbow_flare=0.40,
            set_point_height=0.95,
            release_angle=95.0,
            wrist=1.20,
        ),
    ]

    result = match_shot(shared_base, shared_upper, library)

    assert result.base_player_id == "alpha"
    assert result.upper_player_id == "alpha"
    assert result.base_distance == 0.0
    assert result.upper_distance == 0.0


def test_match_ignores_height_and_wingspan() -> None:
    """Body-size keys do not change the closest motion match."""
    library = _fixture_library()
    close_motion = match_shot(_shot_a_base(), _shot_a_upper(), library)
    swapped_size_base = dict(_shot_a_base())
    swapped_size_upper = dict(_shot_a_upper())
    swapped_size_base["height"] = 1.70
    swapped_size_base["wingspan"] = 1.70
    swapped_size_upper["height"] = 1.70
    swapped_size_upper["wingspan"] = 1.70

    resized = match_shot(swapped_size_base, swapped_size_upper, library)

    assert resized.base_player_id == close_motion.base_player_id
    assert resized.upper_player_id == close_motion.upper_player_id
    assert resized.base_distance == close_motion.base_distance
    assert resized.upper_distance == close_motion.upper_distance
