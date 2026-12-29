"""Local inbox ingest: sidecar validation, resume ledger, and batch isolation."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from hoop_vision.data import load_shot, save_shot
from hoop_vision.match.library import load_library
from hoop_vision.shot import analyze_shot, write_shot_features

REPO_ROOT = Path(__file__).resolve().parents[1]
JOINT_COUNT = 17
FRAME_COUNT = 20


def _write_sidecar(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _valid_sidecar(*, player_id: str = "curry") -> dict[str, object]:
    return {
        "player_id": player_id,
        "player_name": "Stephen Curry",
        "source_type": "phone",
        "shooting_side": "right",
        "source_url": "https://example.invalid/curry-01",
    }


def test_load_sidecar_rejects_missing_required_field(tmp_path: Path) -> None:
    """A sidecar missing a required field raises a validation error."""
    from hoop_vision.library.sidecar import SidecarError, load_inbox_sidecar

    payload = _valid_sidecar()
    del payload["player_name"]
    path = tmp_path / "curry" / "clip.json"
    _write_sidecar(path, payload)

    with pytest.raises(SidecarError, match="player_name"):
        load_inbox_sidecar(path, folder_player_id="curry")


def test_load_sidecar_without_license_is_valid(tmp_path: Path) -> None:
    """License is optional; a sidecar without it still loads."""
    from hoop_vision.library.sidecar import load_inbox_sidecar

    path = tmp_path / "curry" / "clip.json"
    _write_sidecar(path, _valid_sidecar())

    sidecar = load_inbox_sidecar(path, folder_player_id="curry")

    assert sidecar.player_id == "curry"
    assert sidecar.player_name == "Stephen Curry"


def test_load_sidecar_ignores_leftover_license(tmp_path: Path) -> None:
    """Old sidecars that still contain license remain valid."""
    from hoop_vision.library.sidecar import load_inbox_sidecar

    payload = _valid_sidecar()
    payload["license"] = "owned-self-capture"
    path = tmp_path / "curry" / "clip.json"
    _write_sidecar(path, payload)

    sidecar = load_inbox_sidecar(path, folder_player_id="curry")

    assert sidecar.player_id == "curry"
    assert not hasattr(sidecar, "license")


def test_load_sidecar_rejects_bad_source_type(tmp_path: Path) -> None:
    """source_type must be phone or broadcast."""
    from hoop_vision.library.sidecar import SidecarError, load_inbox_sidecar

    payload = _valid_sidecar()
    payload["source_type"] = "youtube"
    path = tmp_path / "curry" / "clip.json"
    _write_sidecar(path, payload)

    with pytest.raises(SidecarError, match="source_type"):
        load_inbox_sidecar(path, folder_player_id="curry")


def test_resolve_inbox_root_honors_hoop_data_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Inbox root is {HOOP_DATA_ROOT}/inbox when the env var is set."""
    from hoop_vision.data.paths import resolve_inbox_root

    monkeypatch.setenv("HOOP_DATA_ROOT", str(tmp_path))
    assert resolve_inbox_root() == tmp_path / "inbox"


def test_load_sidecar_rejects_player_id_mismatch(tmp_path: Path) -> None:
    """Sidecar player_id must match the inbox folder name."""
    from hoop_vision.library.sidecar import SidecarError, load_inbox_sidecar

    path = tmp_path / "curry" / "clip.json"
    _write_sidecar(path, _valid_sidecar(player_id="kobe"))

    with pytest.raises(SidecarError, match="player_id"):
        load_inbox_sidecar(path, folder_player_id="curry")


def _jumpshot_joints() -> np.ndarray:
    joints = np.zeros((FRAME_COUNT, JOINT_COUNT, 2), dtype=np.float32)
    for t in range(FRAME_COUNT):
        joints[t, 5] = (40.0, 50.0)
        joints[t, 6] = (80.0, 50.0)
        joints[t, 8] = (85.0, 80.0)
        joints[t, 10] = (90.0, 95.0 - 3.0 * t)
        joints[t, 11] = (48.0, 100.0)
        joints[t, 12] = (72.0, 100.0)
        joints[t, 13] = (48.0 - (8.0 if t == 4 else 0.0), 140.0 + (10.0 if t == 4 else 0.0))
        joints[t, 14] = (72.0 + (8.0 if t == 4 else 0.0), 140.0 + (10.0 if t == 4 else 0.0))
        joints[t, 15] = (40.0, 180.0)
        joints[t, 16] = (80.0, 180.0)
        if t >= 10:
            joints[t, 10] = (90.0, 20.0)
    joints[10, 10] = (90.0, 28.0)
    return joints


def _save_analyzed_clip(
    processed_root: Path,
    catalog_path: Path,
    shot_id: str,
    player_id: str,
    player_name: str,
):
    joints = _jumpshot_joints()
    keypoints_3d = np.zeros((FRAME_COUNT, JOINT_COUNT, 3), dtype=np.float32)
    keypoints_3d[:, :, :2] = joints
    scores = np.full((FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32)
    timestamps = np.arange(FRAME_COUNT, dtype=np.float32) / 30.0
    record = save_shot(
        shot_id,
        keypoints_3d,
        joints,
        scores,
        timestamps,
        source_type="phone",
        fps=30.0,
        player_name=player_name,
        labels={"player_id": player_id},
        processed_root=processed_root,
        catalog_path=catalog_path,
    )
    write_shot_features(record.record_dir, analyze_shot(record))
    return load_shot(
        shot_id,
        record.meta.run_id,
        processed_root=processed_root,
        catalog_path=catalog_path,
    )


def _place_inbox_clip(
    inbox_root: Path,
    *,
    player_id: str,
    clip_stem: str,
    sidecar: dict[str, object] | None = None,
    video_bytes: bytes = b"clip-bytes",
) -> Path:
    player_dir = inbox_root / player_id
    player_dir.mkdir(parents=True, exist_ok=True)
    video_path = player_dir / f"{clip_stem}.mp4"
    video_path.write_bytes(video_bytes)
    if sidecar is not None:
        _write_sidecar(player_dir / f"{clip_stem}.json", sidecar)
    return video_path


def _ingest_roots(tmp_path: Path) -> dict[str, Path]:
    return {
        "inbox_root": tmp_path / "inbox",
        "library_root": tmp_path / "library",
        "processed_root": tmp_path / "processed",
        "catalog_path": tmp_path / "catalog" / "shots.sqlite",
        "report_root": tmp_path / "artifacts" / "library_ingest",
    }


def _accepting_processor(processed_root: Path, catalog_path: Path):
    calls: list[str] = []

    def process_clip(clip, video_path: Path):
        calls.append(clip.shot_id)
        return _save_analyzed_clip(
            processed_root,
            catalog_path,
            clip.shot_id,
            clip.player_id,
            clip.player_name,
        )

    process_clip.calls = calls
    return process_clip


def _load_ingest_cli():
    script_path = REPO_ROOT / "scripts" / "ingest_library.py"
    spec = importlib.util.spec_from_file_location("ingest_library_cli", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ingest_skips_accepted_clip_on_second_run(tmp_path: Path) -> None:
    """A second run with the same hash and PIPELINE_VERSION does not reprocess."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="catch-and-shoot",
        sidecar=_valid_sidecar(),
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])

    first = ingest_inbox(process_clip=process_clip, **roots)
    second = ingest_inbox(process_clip=process_clip, **roots)

    assert first.accepted == 1
    assert first.skipped == 0
    assert process_clip.calls == ["curry-catch-and-shoot"]
    assert second.accepted == 0
    assert second.skipped == 1
    assert process_clip.calls == ["curry-catch-and-shoot"]
    assert second.library_index_path == roots["library_root"] / "library.json"
    assert load_library(roots["library_root"])[0].player_id == "curry"


def test_ingest_skips_rejected_clip_on_second_run(tmp_path: Path) -> None:
    """Rejected invalid input is skipped until the content hash or pipeline changes."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    payload = _valid_sidecar()
    payload["source_type"] = "youtube"
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="bad-sidecar",
        sidecar=payload,
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])

    first = ingest_inbox(process_clip=process_clip, **roots)
    second = ingest_inbox(process_clip=process_clip, **roots)

    assert first.rejected == 1
    assert first.skipped == 0
    assert process_clip.calls == []
    assert second.rejected == 0
    assert second.skipped == 1
    assert process_clip.calls == []


def test_ingest_deleted_accepted_record_does_not_abort(tmp_path: Path) -> None:
    """A missing accepted processed record does not abort; remaining clips rebuild library.json."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="alpha",
        clip_stem="gone",
        sidecar=_valid_sidecar(player_id="alpha") | {"player_name": "Alpha"},
        video_bytes=b"gone-clip",
    )
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="beta",
        clip_stem="kept",
        sidecar=_valid_sidecar(player_id="beta") | {"player_name": "Beta"},
        video_bytes=b"kept-clip",
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])
    first = ingest_inbox(process_clip=process_clip, **roots)
    gone = next(clip for clip in first.clips if clip.clip_stem == "gone")
    shutil.rmtree(roots["processed_root"] / gone.shot_id / gone.run_id)
    (roots["inbox_root"] / "alpha" / "gone.mp4").unlink()
    (roots["inbox_root"] / "alpha" / "gone.json").unlink()

    second = ingest_inbox(process_clip=process_clip, **roots)

    assert second.report_path.is_file()
    assert second.library_index_path == roots["library_root"] / "library.json"
    players = load_library(roots["library_root"])
    assert [player.player_id for player in players] == ["beta"]
    payload = json.loads(second.report_path.read_text(encoding="utf-8"))
    assert payload["skipped"] == 1
    assert payload["accepted"] == 0
    assert payload["failed"] == 1
    stems = {item["clip_stem"]: item for item in payload["clips"]}
    assert set(stems) == {"kept", "gone"}
    assert stems["kept"]["status"] == "skipped"
    assert stems["gone"]["status"] == "failed"
    assert stems["gone"]["reason"]


def test_ingest_reprocesses_accepted_clip_when_record_missing(tmp_path: Path) -> None:
    """Skip-by-hash does not apply when the accepted processed record cannot be loaded."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="catch-and-shoot",
        sidecar=_valid_sidecar(),
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])
    first = ingest_inbox(process_clip=process_clip, **roots)
    accepted = first.clips[0]
    shutil.rmtree(roots["processed_root"] / accepted.shot_id / accepted.run_id)

    second = ingest_inbox(process_clip=process_clip, **roots)

    assert process_clip.calls == ["curry-catch-and-shoot", "curry-catch-and-shoot"]
    assert second.accepted == 1
    assert second.skipped == 0
    assert second.report_path.is_file()
    assert load_library(roots["library_root"])[0].player_id == "curry"


def test_ingest_failed_clip_does_not_abort_batch(tmp_path: Path) -> None:
    """One processing error is isolated; later clips still process."""
    from hoop_vision.library.ingest import ingest_inbox
    from hoop_vision.match.build import LibraryClip

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="alpha",
        clip_stem="first",
        sidecar=_valid_sidecar(player_id="alpha") | {"player_name": "Alpha"},
        video_bytes=b"first-clip",
    )
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="beta",
        clip_stem="second",
        sidecar=_valid_sidecar(player_id="beta") | {"player_name": "Beta"},
        video_bytes=b"second-clip",
    )

    def process_clip(clip: LibraryClip, _video_path: Path):
        if clip.shot_id == "alpha-first":
            raise RuntimeError("pose exploded")
        return _save_analyzed_clip(
            roots["processed_root"],
            roots["catalog_path"],
            clip.shot_id,
            clip.player_id,
            clip.player_name,
        )

    report = ingest_inbox(process_clip=process_clip, **roots)

    assert report.failed == 1
    assert report.accepted == 1
    assert report.rejected == 0
    players = load_library(roots["library_root"])
    assert [player.player_id for player in players] == ["beta"]
    payload = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert payload["failed"] == 1
    assert payload["accepted"] == 1
    statuses = {item["clip_stem"]: item["status"] for item in payload["clips"]}
    assert statuses["first"] == "failed"
    assert statuses["second"] == "accepted"


def test_ingest_rebuilds_library_through_median_aggregation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Inbox rebuild writes one median signature per player via build_library_from_records."""
    from hoop_vision.library.ingest import ingest_inbox
    from hoop_vision.match.build import LibraryClip
    from hoop_vision.match.library import build_library_from_records

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="shot-a",
        sidecar=_valid_sidecar(),
        video_bytes=b"clip-a",
    )
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="shot-b",
        sidecar=_valid_sidecar(),
        video_bytes=b"clip-b",
    )
    recorded: list[tuple[Path, int]] = []

    def process_clip(clip: LibraryClip, _video_path: Path):
        return _save_analyzed_clip(
            roots["processed_root"],
            roots["catalog_path"],
            clip.shot_id,
            clip.player_id,
            clip.player_name,
        )

    def capturing_build(library_root: Path, records):
        recorded.append((library_root, len(records)))
        return build_library_from_records(library_root, records)

    monkeypatch.setattr(
        "hoop_vision.library.ingest.build_library_from_records",
        capturing_build,
    )
    report = ingest_inbox(process_clip=process_clip, **roots)

    assert report.accepted == 2
    assert recorded == [(roots["library_root"], 2)]
    players = load_library(roots["library_root"])
    assert [player.player_id for player in players] == ["curry"]
    assert players[0].base_features
    assert players[0].upper_features


def test_ingest_failed_clip_is_retried_on_next_run(tmp_path: Path) -> None:
    """Unexpected processing failures are retried; accepted and rejected are not."""
    from hoop_vision.library.ingest import ingest_inbox
    from hoop_vision.match.build import LibraryClip

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="flaky",
        sidecar=_valid_sidecar(),
    )
    attempts = {"count": 0}

    def process_clip(clip: LibraryClip, _video_path: Path):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient")
        return _save_analyzed_clip(
            roots["processed_root"],
            roots["catalog_path"],
            clip.shot_id,
            clip.player_id,
            clip.player_name,
        )

    first = ingest_inbox(process_clip=process_clip, **roots)
    second = ingest_inbox(process_clip=process_clip, **roots)

    assert first.failed == 1
    assert second.accepted == 1
    assert attempts["count"] == 2
    assert load_library(roots["library_root"])[0].player_id == "curry"


def test_ingest_rejects_empty_base_or_upper_features(tmp_path: Path) -> None:
    """QC rejects a processed clip that lacks Base or Upper features."""
    from hoop_vision.library.ingest import ingest_inbox
    from hoop_vision.match.build import LibraryClip

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="empty-features",
        sidecar=_valid_sidecar(),
    )

    def process_clip(clip: LibraryClip, _video_path: Path):
        joints = _jumpshot_joints()
        keypoints_3d = np.zeros((FRAME_COUNT, JOINT_COUNT, 3), dtype=np.float32)
        keypoints_3d[:, :, :2] = joints
        scores = np.full((FRAME_COUNT, JOINT_COUNT), 0.95, dtype=np.float32)
        timestamps = np.arange(FRAME_COUNT, dtype=np.float32) / 30.0
        record = save_shot(
            clip.shot_id,
            keypoints_3d,
            joints,
            scores,
            timestamps,
            source_type="phone",
            fps=30.0,
            player_name=clip.player_name,
            labels={"player_id": clip.player_id},
            processed_root=roots["processed_root"],
            catalog_path=roots["catalog_path"],
        )
        return load_shot(
            clip.shot_id,
            record.meta.run_id,
            processed_root=roots["processed_root"],
            catalog_path=roots["catalog_path"],
        )

    report = ingest_inbox(process_clip=process_clip, **roots)

    assert report.rejected == 1
    assert report.accepted == 0
    assert report.library_index_path is None


def test_ingest_missing_inbox_root_is_empty_scan(tmp_path: Path) -> None:
    """A missing inbox directory is an empty scan, not a setup failure."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    report = ingest_inbox(**roots)

    assert report.accepted == 0
    assert report.rejected == 0
    assert report.skipped == 0
    assert report.failed == 0
    assert report.report_path.is_file()
    assert report.library_index_path is None


def test_ingest_cli_prints_report_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """ingest_library.py parses overrides, calls the package, and prints the report path."""
    from hoop_vision.library.ingest import ingest_inbox as package_ingest

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="catch-and-shoot",
        sidecar=_valid_sidecar(),
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])
    cli = _load_ingest_cli()
    monkeypatch.setattr(
        cli,
        "ingest_inbox",
        lambda **kwargs: package_ingest(process_clip=process_clip, **kwargs),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ingest_library.py",
            "--inbox-root",
            str(roots["inbox_root"]),
            "--library-root",
            str(roots["library_root"]),
            "--processed-root",
            str(roots["processed_root"]),
            "--catalog-path",
            str(roots["catalog_path"]),
            "--report-root",
            str(roots["report_root"]),
        ],
    )

    cli.main()

    captured = capsys.readouterr().out.strip().splitlines()
    assert any(line.endswith("report.json") for line in captured)
    assert str(roots["library_root"] / "library.json") in captured
    assert Path(captured[0]).is_file()


def test_ingest_unloadable_accepted_rewrites_empty_library(tmp_path: Path) -> None:
    """Accepted rows that cannot load rewrite library.json with no players."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="catch-and-shoot",
        sidecar=_valid_sidecar(),
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])
    first = ingest_inbox(process_clip=process_clip, **roots)
    accepted = first.clips[0]
    shutil.rmtree(roots["processed_root"] / accepted.shot_id / accepted.run_id)
    (roots["inbox_root"] / "curry" / "catch-and-shoot.mp4").unlink()
    (roots["inbox_root"] / "curry" / "catch-and-shoot.json").unlink()

    second = ingest_inbox(process_clip=process_clip, **roots)

    assert second.library_index_path == roots["library_root"] / "library.json"
    assert load_library(roots["library_root"]) == []
    payload = json.loads(second.report_path.read_text(encoding="utf-8"))
    assert payload["failed"] == 1
    assert payload["clips"][0]["clip_stem"] == "catch-and-shoot"
    assert payload["clips"][0]["status"] == "failed"
    assert payload["clips"][0]["reason"]


def test_ingest_empty_inbox_does_not_rewrite_library(tmp_path: Path) -> None:
    """An empty accepted ledger leaves a manifest-built library.json in place."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    index = roots["library_root"] / "library.json"
    index.parent.mkdir(parents=True, exist_ok=True)
    before = '{"players": [{"player_id": "manifest"}]}\n'
    index.write_text(before, encoding="utf-8")

    report = ingest_inbox(**roots)

    assert report.library_index_path is None
    assert index.read_text(encoding="utf-8") == before


def test_ingest_distinct_shot_ids_across_player_folders(tmp_path: Path) -> None:
    """The same clip stem in two player folders becomes two shot_ids and two library players."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="alpha",
        clip_stem="jumper",
        sidecar=_valid_sidecar(player_id="alpha") | {"player_name": "Alpha"},
        video_bytes=b"alpha-jumper",
    )
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="beta",
        clip_stem="jumper",
        sidecar=_valid_sidecar(player_id="beta") | {"player_name": "Beta"},
        video_bytes=b"beta-jumper",
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])

    report = ingest_inbox(process_clip=process_clip, **roots)

    shot_ids = {clip.shot_id for clip in report.clips}
    assert shot_ids == {"alpha-jumper", "beta-jumper"}
    assert report.accepted == 2
    players = load_library(roots["library_root"])
    assert [player.player_id for player in players] == ["alpha", "beta"]


def test_ingest_rejects_missing_video(tmp_path: Path) -> None:
    """A sidecar without a matching video is an isolated reject."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    _write_sidecar(roots["inbox_root"] / "curry" / "clip.json", _valid_sidecar())
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])

    report = ingest_inbox(process_clip=process_clip, **roots)

    assert report.rejected == 1
    assert report.accepted == 0
    assert process_clip.calls == []
    assert report.clips[0].reason == "missing video"


def test_ingest_rejects_missing_sidecar(tmp_path: Path) -> None:
    """A video without a sidecar is an isolated reject."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(roots["inbox_root"], player_id="curry", clip_stem="clip")
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])

    report = ingest_inbox(process_clip=process_clip, **roots)

    assert report.rejected == 1
    assert report.accepted == 0
    assert process_clip.calls == []
    assert report.clips[0].reason == "missing sidecar"


def test_ingest_accepts_provenance_only_sidecar(tmp_path: Path) -> None:
    """A sidecar may supply provenance instead of source_url."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    payload = _valid_sidecar()
    del payload["source_url"]
    payload["provenance"] = "owned backyard capture"
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="catch-and-shoot",
        sidecar=payload,
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])

    report = ingest_inbox(process_clip=process_clip, **roots)

    assert report.accepted == 1
    assert report.rejected == 0
    assert load_library(roots["library_root"])[0].player_id == "curry"


def test_ingest_writes_report_when_rebuild_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Aggregation errors still write report.json, then fail the run."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="catch-and-shoot",
        sidecar=_valid_sidecar(),
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])

    def exploding_build(_library_root: Path, _records):
        raise RuntimeError("median exploded")

    monkeypatch.setattr(
        "hoop_vision.library.ingest.build_library_from_records",
        exploding_build,
    )

    with pytest.raises(RuntimeError, match="median exploded"):
        ingest_inbox(process_clip=process_clip, **roots)

    reports = list(roots["report_root"].glob("*/report.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["rebuild_error"] == "median exploded"
    assert payload["accepted"] == 1


def test_ingest_unexpected_accepted_load_error_fails_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Unexpected load errors abort ingest; report.json still records the clip outcomes."""
    from hoop_vision.library.ingest import ingest_inbox

    roots = _ingest_roots(tmp_path)
    _place_inbox_clip(
        roots["inbox_root"],
        player_id="curry",
        clip_stem="catch-and-shoot",
        sidecar=_valid_sidecar(),
    )
    process_clip = _accepting_processor(roots["processed_root"], roots["catalog_path"])
    ingest_inbox(process_clip=process_clip, **roots)
    (roots["inbox_root"] / "curry" / "catch-and-shoot.mp4").unlink()
    (roots["inbox_root"] / "curry" / "catch-and-shoot.json").unlink()

    def boom(*_args, **_kwargs):
        raise RuntimeError("disk melted")

    monkeypatch.setattr("hoop_vision.library.ingest.load_shot", boom)

    with pytest.raises(RuntimeError, match="disk melted"):
        ingest_inbox(process_clip=process_clip, **roots)

    reports = list(roots["report_root"].glob("*/report.json"))
    assert len(reports) == 2
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in reports]
    assert any(item.get("rebuild_error") == "disk melted" for item in payloads)
