"""Safe file validation, upload handling, and path traversal prevention utilities."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned or f"upload_{uuid.uuid4().hex[:8]}.mp4"


def ensure_within_directory(candidate: Path, root: Path) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    if resolved_root not in resolved_candidate.parents and resolved_candidate != resolved_root:
        raise HTTPException(status_code=400, detail="Invalid path outside allowed workspace directory.")
    return resolved_candidate


async def save_upload_streaming(
    upload: UploadFile,
    dest_dir: Path,
    max_bytes: int,
    allowed_extensions: set[str] = ALLOWED_VIDEO_EXTENSIONS,
) -> tuple[Path, int]:
    if not upload.filename:
        raise HTTPException(status_code=400, detail="Missing filename on upload.")

    safe_name = sanitize_filename(upload.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed_extensions)}",
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    target = ensure_within_directory(dest_dir / unique_name, dest_dir)

    total_bytes = 0
    chunk_size = 1024 * 1024
    try:
        with open(target, "wb") as out_f:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
                    )
                out_f.write(chunk)
    except Exception:
        if target.exists():
            target.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    return target, total_bytes
