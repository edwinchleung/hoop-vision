"""In-process single-flight upload, library ingest, and propose-clips jobs."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from hoop_vision.api.library_ingest import run_library_ingest
from hoop_vision.api.library_propose import LibraryProposeRequest, run_library_propose
from hoop_vision.api.payloads import upload_result_payload
from hoop_vision.app.pipeline import process_upload
from hoop_vision.library.upload import LibraryUploadRequest

JobStatus = Literal["queued", "running", "succeeded", "failed"]
JobStage = Literal["upload", "lock", "pose", "match", "done"]
LibraryIngestStage = Literal["upload", "ingest", "done"]
LibraryProposeStage = Literal["upload", "propose", "done"]


@dataclass
class LibraryIngestJob:
    """Mutable in-memory library ingest job state."""

    job_id: str
    status: JobStatus = "queued"
    stage: LibraryIngestStage = "upload"
    error: str | None = None
    result: dict[str, object] | None = None


@dataclass
class LibraryProposeJob:
    """Mutable in-memory library propose-clips job state."""

    job_id: str
    status: JobStatus = "queued"
    stage: LibraryProposeStage = "upload"
    error: str | None = None
    result: dict[str, object] | None = None


@dataclass
class UploadJob:
    """Mutable in-memory upload job state."""

    job_id: str
    status: JobStatus = "queued"
    stage: JobStage = "upload"
    error: str | None = None
    result: dict[str, object] | None = None
    _bytes: bytes = field(repr=False, default=b"")
    _filename: str = field(repr=False, default="upload.mp4")
    source_type: str = "phone"
    shooting_side: str = "right"
    click_xy: tuple[float, float] | None = None
    click_frame: int = 0
    jersey_number: int | None = None
    team_color: str | None = None
    processed_root: Path | None = None
    catalog_path: Path | None = None


class UploadJobManager:
    """Runs one upload, library ingest, or propose-clips job at a time."""

    def __init__(self) -> None:
        self._jobs: dict[str, UploadJob] = {}
        self._ingest_jobs: dict[str, LibraryIngestJob] = {}
        self._propose_jobs: dict[str, LibraryProposeJob] = {}
        self._slot = threading.Lock()
        self._slot_held = False
        self._jobs_lock = threading.Lock()

    def try_start_job(
        self,
        *,
        video_bytes: bytes,
        filename: str,
        source_type: str,
        shooting_side: str,
        click_xy: tuple[float, float] | None,
        click_frame: int,
        jersey_number: int | None,
        team_color: str | None,
        processed_root: Path,
        catalog_path: Path,
    ) -> UploadJob | None:
        """Create and queue a job when the single-flight slot is free."""
        if not self._slot.acquire(blocking=False):
            return None
        self._slot_held = True
        job = UploadJob(
            job_id=str(uuid.uuid4()),
            _bytes=video_bytes,
            _filename=filename,
            source_type=source_type,
            shooting_side=shooting_side,
            click_xy=click_xy,
            click_frame=click_frame,
            jersey_number=jersey_number,
            team_color=team_color,
            processed_root=processed_root,
            catalog_path=catalog_path,
        )
        with self._jobs_lock:
            self._jobs[job.job_id] = job
        worker = threading.Thread(target=self._run_job, args=(job.job_id,), daemon=True)
        worker.start()
        return job

    def get_job(self, job_id: str) -> UploadJob | None:
        """Return a job by id."""
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def try_start_library_ingest(self, request: LibraryUploadRequest) -> LibraryIngestJob | None:
        """Queue a validated library ingest job when the single-flight slot is free."""
        if not self._slot.acquire(blocking=False):
            return None
        self._slot_held = True
        job = LibraryIngestJob(job_id=str(uuid.uuid4()))
        with self._jobs_lock:
            self._ingest_jobs[job.job_id] = job
        worker = threading.Thread(target=self._run_library_ingest, args=(job, request), daemon=True)
        worker.start()
        return job

    def get_library_ingest_job(self, job_id: str) -> LibraryIngestJob | None:
        """Return a library ingest job by id."""
        with self._jobs_lock:
            return self._ingest_jobs.get(job_id)

    def try_start_library_propose(self, request: LibraryProposeRequest) -> LibraryProposeJob | None:
        """Queue a propose-clips job when the single-flight slot is free."""
        if not self._slot.acquire(blocking=False):
            return None
        self._slot_held = True
        job = LibraryProposeJob(job_id=str(uuid.uuid4()))
        with self._jobs_lock:
            self._propose_jobs[job.job_id] = job
        worker = threading.Thread(
            target=self._run_library_propose, args=(job, request), daemon=True
        )
        worker.start()
        return job

    def get_library_propose_job(self, job_id: str) -> LibraryProposeJob | None:
        """Return a library propose-clips job by id."""
        with self._jobs_lock:
            return self._propose_jobs.get(job_id)

    def job_snapshot(
        self, job: UploadJob | LibraryIngestJob | LibraryProposeJob
    ) -> dict[str, object]:
        """Return a JSON-ready view of job state."""
        return {
            "job_id": job.job_id,
            "status": job.status,
            "stage": job.stage,
            "error": job.error,
            "result": job.result,
        }

    def _run_job(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if job is None:
            self._release_slot()
            return
        job.status = "running"
        try:

            def on_stage(stage: str) -> None:
                if stage in {"upload", "lock", "pose", "match"}:
                    job.stage = stage  # type: ignore[assignment]

            upload = process_upload(
                job._bytes,
                job._filename,
                processed_root=job.processed_root,
                catalog_path=job.catalog_path,
                source_type=job.source_type,
                shooting_side=job.shooting_side,
                click_xy=job.click_xy,
                click_frame=job.click_frame,
                jersey_number=job.jersey_number,
                team_color=job.team_color,
                on_stage=on_stage,
            )
            job.result = upload_result_payload(upload)
            job.status = "succeeded"
            job.stage = "done"
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.stage = "done"
        finally:
            self._release_slot()

    def _run_library_ingest(self, job: LibraryIngestJob, request: LibraryUploadRequest) -> None:
        job.status = "running"
        job.stage = "ingest"
        try:
            job.result = run_library_ingest(request)
            status: JobStatus = "succeeded"
        except Exception as exc:
            job.error = str(exc)
            status = "failed"
        finally:
            self._release_slot()
        job.stage = "done"
        job.status = status

    def _run_library_propose(self, job: LibraryProposeJob, request: LibraryProposeRequest) -> None:
        job.status = "running"
        job.stage = "propose"
        try:
            job.result = run_library_propose(request)
            status: JobStatus = "succeeded"
        except Exception as exc:
            job.error = str(exc)
            status = "failed"
        finally:
            self._release_slot()
        job.stage = "done"
        job.status = status

    def _release_slot(self) -> None:
        if self._slot_held:
            self._slot_held = False
            self._slot.release()
