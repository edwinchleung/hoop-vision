"""FastAPI application factory and HTTP routes."""

from __future__ import annotations

import os
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response

from hoop_vision.api.jobs import UploadJobManager
from hoop_vision.api.library_ingest import parse_library_clips, parse_library_range_source
from hoop_vision.api.library_propose import (
    LibraryProposeRequest,
    inspect_library_timing,
    inspect_library_timing_path,
    inspect_propose_video,
    write_library_temp_video,
)
from hoop_vision.api.payloads import (
    catalog_row_payload,
    library_players_payload,
    pose_endpoint_payload,
    shot_detail_payload,
)
from hoop_vision.api.preview import jpeg_from_shot_record, jpeg_from_video_bytes
from hoop_vision.app.pipeline import fixture_mode
from hoop_vision.data.catalog_pose import latest_catalog_for_player
from hoop_vision.data.export import query_records
from hoop_vision.data.paths import resolve_data_roots, resolve_library_root
from hoop_vision.data.records import load_shot
from hoop_vision.data.schema import SOURCE_TYPES
from hoop_vision.ingest.cues import (
    LockCueError,
    parse_click_frame,
    parse_click_xy,
    parse_jersey_number,
    parse_team_color,
)
from hoop_vision.ingest.detect import (
    BALL_WEIGHTS_NAME,
    PLAYERS_WEIGHTS_NAME,
    resolve_model_root,
)
from hoop_vision.library.upload import (
    LibraryUploadError,
    LibraryUploadRequest,
    validate_library_upload,
    validate_library_upload_metadata,
)
from hoop_vision.match.library import LIBRARY_INDEX_NAME, load_library
from hoop_vision.pose.extract import pose_weights_path, resolve_pose_device
from hoop_vision.versioning import PIPELINE_VERSION, SCHEMA_VERSION

SHOOTING_SIDES = frozenset({"left", "right"})


def create_app() -> FastAPI:
    """Build the HoopVision HTTP API."""
    app = FastAPI(title="HoopVision API")
    jobs = UploadJobManager()

    @app.get("/health")
    def health() -> PlainTextResponse:
        """Liveness probe."""
        return PlainTextResponse("ok")

    @app.get("/status")
    def status() -> dict[str, object]:
        """Report fixture mode, roots, versions, and artifact availability."""
        model_root = resolve_model_root()
        library_root = resolve_library_root()
        return {
            "fixture": fixture_mode(),
            "device": resolve_pose_device(),
            "data_root": _display_data_root(),
            "model_root": str(model_root),
            "pipeline_version": PIPELINE_VERSION,
            "schema_version": SCHEMA_VERSION,
            "models": {
                "players": (model_root / PLAYERS_WEIGHTS_NAME).is_file(),
                "ball": (model_root / BALL_WEIGHTS_NAME).is_file(),
                "pose": pose_weights_path(model_root).is_file(),
            },
            "library": (library_root / LIBRARY_INDEX_NAME).is_file(),
        }

    @app.post("/uploads", status_code=202)
    async def create_upload(
        file: Annotated[UploadFile, File()],
        source_type: Annotated[str, Form()] = "phone",
        shooting_side: Annotated[str, Form()] = "right",
        click_x: Annotated[float | None, Form()] = None,
        click_y: Annotated[float | None, Form()] = None,
        click_frame: Annotated[int | None, Form()] = None,
        jersey_number: Annotated[int | None, Form()] = None,
        team_color: Annotated[str | None, Form()] = None,
    ) -> dict[str, object]:
        """Queue a single-flight upload job."""
        body = await file.read()
        if not body:
            raise HTTPException(status_code=400, detail="upload is empty")
        if source_type not in SOURCE_TYPES:
            raise HTTPException(status_code=400, detail="invalid source_type")
        if shooting_side not in SHOOTING_SIDES:
            raise HTTPException(status_code=400, detail="invalid shooting_side")
        try:
            click_xy = parse_click_xy(click_x, click_y)
            frame_index = parse_click_frame(click_frame)
            jersey = parse_jersey_number(jersey_number)
            team = parse_team_color(team_color)
        except LockCueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        processed_root, catalog_path = resolve_data_roots()
        filename = file.filename or "upload.mp4"
        job = jobs.try_start_job(
            video_bytes=body,
            filename=filename,
            source_type=source_type,
            shooting_side=shooting_side,
            click_xy=click_xy,
            click_frame=frame_index,
            jersey_number=jersey,
            team_color=team,
            processed_root=processed_root,
            catalog_path=catalog_path,
        )
        if job is None:
            raise HTTPException(status_code=409, detail="upload already in progress")
        return {"job_id": job.job_id, "status": "queued"}

    @app.get("/uploads/{job_id}")
    def get_upload(job_id: str) -> dict[str, object]:
        """Return upload job status and result payload."""
        job = jobs.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return jobs.job_snapshot(job)

    @app.get("/shots")
    def get_shots(
        shot_id: str | None = None,
        player_name: str | None = None,
        source_type: str | None = None,
        quality_flag: str | None = None,
    ) -> dict[str, object]:
        """List catalog rows with optional filters."""
        _processed, catalog_path = resolve_data_roots()
        rows = query_records(
            shot_id=shot_id,
            player_name=player_name,
            source_type=source_type,
            require_quality_flags=[quality_flag] if quality_flag is not None else None,
            catalog_path=catalog_path,
        )
        return {"shots": [catalog_row_payload(row) for row in rows]}

    @app.get("/shots/{shot_id}/{run_id}")
    def get_shot_detail(shot_id: str, run_id: str) -> dict[str, object]:
        """Load one shot record with phases and features."""
        processed_root, catalog_path = resolve_data_roots()
        try:
            record = load_shot(
                shot_id,
                run_id,
                processed_root=processed_root,
                catalog_path=catalog_path,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="shot not found") from exc
        return shot_detail_payload(record)

    @app.get("/shots/{shot_id}/{run_id}/pose")
    def get_shot_pose(shot_id: str, run_id: str) -> dict[str, object]:
        """Return pose playback arrays for a stored shot."""
        processed_root, catalog_path = resolve_data_roots()
        try:
            record = load_shot(
                shot_id,
                run_id,
                processed_root=processed_root,
                catalog_path=catalog_path,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="shot not found") from exc
        return pose_endpoint_payload(record)

    @app.get("/frames/{shot_id}/{run_id}/preview")
    def get_frame_preview(shot_id: str, run_id: str) -> Response:
        """Return a JPEG preview from stored pose overlays."""
        processed_root, catalog_path = resolve_data_roots()
        try:
            record = load_shot(
                shot_id,
                run_id,
                processed_root=processed_root,
                catalog_path=catalog_path,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="shot not found") from exc
        try:
            jpeg = jpeg_from_shot_record(record)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="preview unavailable") from exc
        return Response(content=jpeg, media_type="image/jpeg")

    @app.post("/preview")
    async def preview_upload(
        file: Annotated[UploadFile, File()],
        frame: Annotated[int | None, Form()] = None,
    ) -> Response:
        """Return a JPEG of one frame from an uploaded video."""
        body = await file.read()
        try:
            frame_index = parse_click_frame(frame)
            jpeg, frame_count, fps = jpeg_from_video_bytes(
                body,
                filename=file.filename or "clip.mp4",
                frame_index=frame_index,
            )
        except LockCueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"X-Frame-Count": str(frame_count), "X-Fps": str(fps)},
        )

    @app.get("/library")
    def get_library() -> dict[str, object]:
        """List library players or report a missing index."""
        library_root = resolve_library_root()
        index_path = library_root / LIBRARY_INDEX_NAME
        if not index_path.is_file():
            return {"players": [], "missing": True}
        return {"players": library_players_payload(load_library(library_root)), "missing": False}

    @app.post("/library/ingest", status_code=202)
    async def create_library_ingest(
        files: Annotated[list[UploadFile] | None, File()] = None,
        player_id: Annotated[str, Form()] = "",
        player_name: Annotated[str, Form()] = "",
        source_type: Annotated[str, Form()] = "",
        shooting_side: Annotated[str, Form()] = "",
        source_url: Annotated[str, Form()] = "",
        provenance: Annotated[str, Form()] = "",
        clips: Annotated[str, Form()] = "",
        ranges: Annotated[str, Form()] = "",
    ) -> dict[str, object]:
        """Validate uploaded library clips and queue a single-flight ingest job."""
        videos = [(file.filename or "", await file.read()) for file in files or []]
        try:
            if ranges.strip() and clips.strip():
                raise LibraryUploadError("send either clips or ranges, not both")
            if ranges.strip():
                request = LibraryUploadRequest(
                    player_id=player_id,
                    player_name=player_name,
                    source_type=source_type,
                    shooting_side=shooting_side,
                    source_url=source_url,
                    provenance=provenance,
                    range_source=parse_library_range_source(videos, ranges),
                )
                validate_library_upload_metadata(request)
            else:
                request = LibraryUploadRequest(
                    player_id=player_id,
                    player_name=player_name,
                    source_type=source_type,
                    shooting_side=shooting_side,
                    source_url=source_url,
                    provenance=provenance,
                    clips=parse_library_clips(videos, clips),
                )
                validate_library_upload(request)
        except LibraryUploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = jobs.try_start_library_ingest(request)
        if job is None:
            raise HTTPException(status_code=409, detail="another job is already in progress")
        return {"job_id": job.job_id, "status": "queued"}

    @app.get("/library/ingest/{job_id}")
    def get_library_ingest(job_id: str) -> dict[str, object]:
        """Return library ingest job status and result payload."""
        job = jobs.get_library_ingest_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return jobs.job_snapshot(job)

    @app.post("/library/timing")
    async def library_timing(file: Annotated[UploadFile, File()]) -> dict[str, object]:
        """Return fps and frame count for a Library highlight of at most 40 minutes."""
        body = await file.read()
        try:
            frame_count, fps = inspect_library_timing(body, file.filename or "clip.mp4")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"fps": fps, "frame_count": frame_count}

    @app.post("/library/scene-cuts", status_code=202)
    async def create_library_scene_cuts(
        file: Annotated[UploadFile, File()],
    ) -> dict[str, object]:
        """Queue a single-flight camera-cut scene scan for a Library highlight."""
        body = await file.read()
        filename = file.filename or ""
        if not filename.lower().endswith(".mp4"):
            raise HTTPException(status_code=400, detail="clip must be an .mp4 file")
        try:
            temp_path = write_library_temp_video(body, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            inspect_library_timing_path(temp_path)
        except ValueError as exc:
            temp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = jobs.try_start_library_scene_cuts(video_path=temp_path, filename=filename)
        if job is None:
            temp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=409, detail="another job is already in progress")
        return {"job_id": job.job_id, "status": "queued"}

    @app.get("/library/scene-cuts")
    def get_library_scene_cuts_collection() -> dict[str, object]:
        """Reject GET on the scene-cuts collection so it is not treated as a player id."""
        raise HTTPException(status_code=405, detail="method not allowed")

    @app.get("/library/scene-cuts/{job_id}")
    def get_library_scene_cuts(job_id: str) -> dict[str, object]:
        """Return scene-cut scan job status and result payload."""
        job = jobs.get_library_scene_cuts_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return jobs.job_snapshot(job)

    @app.post("/library/propose-clips", status_code=202)
    async def create_library_propose(
        file: Annotated[UploadFile, File()],
        source_type: Annotated[str, Form()] = "",
        shooting_side: Annotated[str, Form()] = "",
        click_x: Annotated[float | None, Form()] = None,
        click_y: Annotated[float | None, Form()] = None,
        click_frame: Annotated[int | None, Form()] = None,
        scene_start: Annotated[int | None, Form()] = None,
        scene_end: Annotated[int | None, Form()] = None,
        jersey_number: Annotated[int | None, Form()] = None,
        team_color: Annotated[str | None, Form()] = None,
    ) -> dict[str, object]:
        """Queue a single-flight highlight attempt proposal job."""
        body = await file.read()
        filename = file.filename or ""
        if not filename.lower().endswith(".mp4"):
            raise HTTPException(status_code=400, detail="clip must be an .mp4 file")
        if source_type not in SOURCE_TYPES:
            raise HTTPException(status_code=400, detail="invalid source_type")
        if shooting_side not in SHOOTING_SIDES:
            raise HTTPException(status_code=400, detail="invalid shooting_side")
        try:
            click_xy = parse_click_xy(click_x, click_y)
            if click_xy is None:
                raise LockCueError("click is required")
            frame_index = parse_click_frame(click_frame)
            if scene_start is None or scene_end is None:
                raise ValueError("scene_start and scene_end are required")
            jersey = parse_jersey_number(jersey_number)
            team = parse_team_color(team_color)
            inspect_propose_video(body, filename, frame_index, scene_start, scene_end)
        except (LockCueError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = jobs.try_start_library_propose(
            LibraryProposeRequest(
                video_bytes=body,
                filename=filename,
                source_type=source_type,
                shooting_side=shooting_side,
                click_xy=click_xy,
                click_frame=frame_index,
                scene_start=scene_start,
                scene_end=scene_end,
                jersey_number=jersey,
                team_color=team,
            )
        )
        if job is None:
            raise HTTPException(status_code=409, detail="another job is already in progress")
        return {"job_id": job.job_id, "status": "queued"}

    @app.get("/library/propose-clips")
    def get_library_propose_collection() -> dict[str, object]:
        """Reject GET on the propose-clips collection so it is not treated as a player id."""
        raise HTTPException(status_code=405, detail="method not allowed")

    @app.get("/library/propose-clips/{job_id}")
    def get_library_propose(job_id: str) -> dict[str, object]:
        """Return propose-clips job status and result payload."""
        job = jobs.get_library_propose_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return jobs.job_snapshot(job)

    @app.get("/library/{player_id}")
    def get_library_player(player_id: str) -> dict[str, object]:
        """Return one library player's canonical Base and Upper features."""
        library_root = resolve_library_root()
        try:
            players = load_library(library_root)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="library not found") from exc
        match = next((player for player in players if player.player_id == player_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail="player not found")
        _processed, catalog_path = resolve_data_roots()
        latest_shot_id, latest_run_id = latest_catalog_for_player(
            player_id,
            catalog_path=catalog_path,
        )
        return {
            "player_id": match.player_id,
            "player_name": match.player_name,
            "base_features": dict(match.base_features),
            "upper_features": dict(match.upper_features),
            "latest_shot_id": latest_shot_id,
            "latest_run_id": latest_run_id,
        }

    return app


app = create_app()


def _display_data_root() -> str:
    """Return the configured data root or the package default label."""
    env_root = os.environ.get("HOOP_DATA_ROOT", "").strip()
    if env_root:
        return env_root
    return "data"
