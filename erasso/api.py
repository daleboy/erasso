"""FastAPI backend for Erasso."""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from starlette.background import BackgroundTask

from . import __version__

app = FastAPI(title="Erasso", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(tempfile.gettempdir()) / "erasso_uploads"
OUTPUT_DIR = Path(tempfile.gettempdir()) / "erasso_outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
RETENTION_HOURS = float(os.environ.get("ERASSO_RETENTION_HOURS", "24"))


def _purge_expired_files(directory: Path) -> int:
    """Remove stored files older than the retention window and return the count."""
    cutoff = time.time() - RETENTION_HOURS * 3600.0
    removed = 0
    for path in directory.glob("*"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed


_purge_expired_files(OUTPUT_DIR)
_purge_expired_files(UPLOAD_DIR)

_pipeline = None
_pipeline_lock = threading.Lock()


def _configured_concurrency() -> int:
    """Choose a conservative device-aware inference limit."""
    try:
        import torch

        default = 2 if torch.backends.mps.is_available() else 1
    except ModuleNotFoundError:
        default = 1
    configured = os.environ.get("ERASSO_MAX_CONCURRENCY")
    if configured is None:
        return default
    try:
        return max(1, min(4, int(configured)))
    except ValueError:
        return default


PROCESSING_CONCURRENCY = _configured_concurrency()
_processing_slots = asyncio.Semaphore(PROCESSING_CONCURRENCY)

SIZE_PRESETS = {
    "88x31": (88, 31),
    "120x60": (120, 60),
    "160x60": (160, 60),
    "180x60": (180, 60),
}
DOWNLOAD_SIZES = {"original", *SIZE_PRESETS}


class BatchDownloadItem(BaseModel):
    job_id: str
    filename: str


class BatchDownloadRequest(BaseModel):
    items: list[BatchDownloadItem]
    sizes: list[str] = ["original"]


def _create_pipeline():
    from .pipeline import WatermarkRemovalPipeline

    return WatermarkRemovalPipeline()


def get_pipeline():
    """Return the shared pipeline, constructing it once."""
    global _pipeline
    _purge_expired_files(OUTPUT_DIR)
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = _create_pipeline()
    return _pipeline


def _output_for_job(job_id: str) -> Path | None:
    """Resolve a generated output without accepting arbitrary paths."""
    if not re.fullmatch(r"[0-9a-f]{8}", job_id):
        return None
    return next(OUTPUT_DIR.glob(f"{job_id}_clean.*"), None)


def _unique_archive_name(filename: str, suffix: str, used: set[str]) -> str:
    """Build a readable, collision-free filename for a ZIP archive."""
    safe_name = Path(filename.replace("\\", "/")).name or f"result{suffix}"
    stem = Path(safe_name).stem or "result"
    candidate = f"clean_{stem}{suffix}"
    index = 2
    while candidate in used:
        candidate = f"clean_{stem}_{index}{suffix}"
        index += 1
    used.add(candidate)
    return candidate


def _sized_png(file_path: Path, size: str) -> tuple[bytes, tuple[int, int]]:
    """Render a preset-size PNG that preserves the source aspect ratio."""
    with Image.open(file_path) as source:
        image = source.convert("RGB")
    image.thumbnail(SIZE_PRESETS[size], Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), image.size


def _parse_manual_regions(raw: str) -> list[dict[str, float]]:
    """Validate normalized user-confirmed repair rectangles."""
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(422, "Manual regions must be valid JSON") from exc
    if not isinstance(payload, list) or not 1 <= len(payload) <= 8:
        raise HTTPException(422, "Supply between 1 and 8 manual regions")
    normalized = []
    for item in payload:
        if not isinstance(item, dict):
            raise HTTPException(422, "Each manual region must be an object")
        try:
            x = float(item["x"])
            y = float(item["y"])
            width = float(item["width"])
            height = float(item["height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(422, "Each region needs numeric x, y, width, height") from exc
        values = (x, y, width, height)
        if not all(math.isfinite(value) for value in values):
            raise HTTPException(422, "Region values must be finite")
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise HTTPException(422, "Region bounds must be positive")
        if x + width > 1.0001 or y + height > 1.0001:
            raise HTTPException(422, "Region must stay inside the image")
        normalized.append({"x": x, "y": y, "width": width, "height": height})
    total_area = sum(item["width"] * item["height"] for item in normalized)
    if total_area > 0.6:
        raise HTTPException(422, "Manual regions cover too much of the image")
    return normalized


def _save_upload(upload: UploadFile, input_path: Path) -> None:
    with open(input_path, "wb") as file:
        shutil.copyfileobj(upload.file, file)


@app.get("/api/health")
def health():
    """Report service health and concurrency."""
    return {
        "status": "ok",
        "version": __version__,
        "max_concurrency": PROCESSING_CONCURRENCY,
    }


async def _process_upload(upload: UploadFile, pipeline) -> dict:
    if not upload.content_type or not upload.content_type.startswith("image/"):
        return {"filename": upload.filename, "error": "Not an image file"}
    job_id = uuid.uuid4().hex[:8]
    ext = os.path.splitext(upload.filename or "image.png")[1] or ".png"
    input_path = UPLOAD_DIR / f"{job_id}_input{ext}"
    output_path = OUTPUT_DIR / f"{job_id}_clean{ext}"
    try:
        await asyncio.to_thread(_save_upload, upload, input_path)
        async with _processing_slots:
            _, meta = await asyncio.to_thread(
                pipeline.process, str(input_path), str(output_path)
            )
        if meta["status"] == "partial":
            return {
                "filename": upload.filename,
                "status": "error",
                "watermarks_found": meta["watermarks_found"],
                "download_url": None,
                "error": "Residual watermark evidence remained after validation",
            }
        if meta["status"] == "no_watermark":
            await asyncio.to_thread(shutil.copyfile, input_path, output_path)
        return {
            "filename": upload.filename,
            "job_id": job_id,
            "status": meta["status"],
            "watermarks_found": meta["watermarks_found"],
            "download_url": f"/api/download/{job_id}{ext}",
        }
    except Exception as exc:
        return {
            "filename": upload.filename,
            "status": "error",
            "watermarks_found": 0,
            "download_url": None,
            "error": str(exc),
        }
    finally:
        input_path.unlink(missing_ok=True)


@app.post("/api/remove")
async def remove_watermark(files: list[UploadFile] = File(...)):
    """Remove watermarks with bounded, shared-model concurrency."""
    pipeline = await asyncio.to_thread(get_pipeline)
    results = await asyncio.gather(*(_process_upload(upload, pipeline) for upload in files))
    return {"results": results}


@app.post("/api/remove-manual")
async def remove_manual_watermark(
    file: UploadFile = File(...),
    regions: str = Form(...),
):
    """Repair only the rectangles explicitly selected by the user."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(422, "Not an image file")
    normalized = _parse_manual_regions(regions)
    pipeline = await asyncio.to_thread(get_pipeline)
    job_id = uuid.uuid4().hex[:8]
    ext = os.path.splitext(file.filename or "image.png")[1] or ".png"
    input_path = UPLOAD_DIR / f"{job_id}_manual_input{ext}"
    output_path = OUTPUT_DIR / f"{job_id}_clean{ext}"
    try:
        await asyncio.to_thread(_save_upload, file, input_path)
        async with _processing_slots:
            _, meta = await asyncio.to_thread(
                pipeline.process_manual, str(input_path), normalized, str(output_path)
            )
        return {
            "results": [
                {
                    "filename": file.filename,
                    "job_id": job_id,
                    "status": meta["status"],
                    "watermarks_found": meta["watermarks_found"],
                    "download_url": f"/api/download/{job_id}{ext}",
                }
            ]
        }
    except Exception as exc:
        return {
            "results": [
                {
                    "filename": file.filename,
                    "status": "error",
                    "watermarks_found": 0,
                    "download_url": None,
                    "error": str(exc),
                }
            ]
        }
    finally:
        input_path.unlink(missing_ok=True)


@app.get("/api/download/{filename}")
def download(filename: str):
    """Download a processed image."""
    job_id = Path(filename).stem.replace("_clean", "")
    file_path = _output_for_job(job_id)
    if file_path:
        return FileResponse(file_path, filename=f"clean_{file_path.name}")
    raise HTTPException(404, "File not found")


@app.get("/api/download-sized/{filename}")
def download_sized(filename: str, size: str):
    """Download a processed image scaled to fit a preset size."""
    if size not in SIZE_PRESETS:
        raise HTTPException(400, "Unknown download size")
    job_id = Path(filename).stem.replace("_clean", "")
    file_path = _output_for_job(job_id)
    if not file_path:
        raise HTTPException(404, "File not found")
    data, (width, height) = _sized_png(file_path, size)
    return Response(
        content=data,
        media_type="image/png",
        headers={
            "Content-Disposition": (
                f'attachment; filename="clean_{job_id}_{width}x{height}.png"'
            )
        },
    )


@app.post("/api/download-batch")
def download_batch(request: BatchDownloadRequest):
    """Bundle processed outputs, including preset-size variants, into one ZIP."""
    if not request.items:
        raise HTTPException(400, "No files requested")
    sizes = list(dict.fromkeys(request.sizes or ["original"]))
    unknown = next((size for size in sizes if size not in DOWNLOAD_SIZES), None)
    if unknown is not None:
        raise HTTPException(400, f"Unknown download size: {unknown}")

    archive_file = tempfile.NamedTemporaryFile(
        prefix="erasso_batch_", suffix=".zip", delete=False
    )
    archive_path = Path(archive_file.name)
    archive_file.close()
    used_names: set[str] = set()
    included = 0
    try:
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for item in request.items:
                file_path = _output_for_job(item.job_id)
                if not file_path:
                    continue
                if "original" in sizes:
                    archive_name = _unique_archive_name(
                        item.filename, file_path.suffix, used_names
                    )
                    bundle.write(file_path, arcname=archive_name)
                    included += 1
                for size in sizes:
                    if size == "original":
                        continue
                    data, (width, height) = _sized_png(file_path, size)
                    stem = Path(item.filename.replace("\\", "/")).stem or "result"
                    archive_name = _unique_archive_name(
                        f"{stem}_{width}x{height}.png", ".png", used_names
                    )
                    bundle.writestr(archive_name, data)
                    included += 1
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise

    if not included:
        archive_path.unlink(missing_ok=True)
        raise HTTPException(404, "No processed files found")

    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename="erasso-results.zip",
        background=BackgroundTask(archive_path.unlink, missing_ok=True),
    )


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
