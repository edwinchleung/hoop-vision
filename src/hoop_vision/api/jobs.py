"""In-process single-flight upload jobs."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from hoop_vision.api.payloads import upload_result_payload
from hoop_vision.app.pipeline import process_upload

JobStatus = Literal["queued", "running", "succeeded", "failed"]
JobStage = Literal["upload", "lock", "pose", "match", "done"]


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
    """Runs one upload at a time and tracks job records in memory."""

    def __init__(self) -> None:
        self._jobs: dict[str, UploadJob] = {}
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

    def job_snapshot(self, job: UploadJob) -> dict[str, object]:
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

    def _release_slot(self) -> None:
        if self._slot_held:
            self._slot_held = False
            self._slot.release()
