"""Video input reader, browser-compatible H.264 MP4 writer, and resource management."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_URL_CREDS_RE = re.compile(r"(rtsp|rtsps|http|https)://[^/@\s]+@([^/\s]+)", re.IGNORECASE)


def sanitize_source_url(source: str | int | None) -> str:
    """Redact credentials (e.g. rtsp://user:pass@host -> rtsp://***@host) for safe logs & APIs."""
    if source is None:
        return ""
    raw = str(source).strip()
    return _URL_CREDS_RE.sub(r"\1://***@\2", raw)


def validate_frame(frame: np.ndarray | None) -> bool:
    """Verify decoded frame is a valid 3-channel uint8 image of non-trivial size."""
    if frame is None or not isinstance(frame, np.ndarray):
        return False
    if frame.size == 0 or frame.ndim != 3:
        return False
    h, w, c = frame.shape
    return h >= 16 and w >= 16 and c == 3


def probe_available_webcams(max_index: int = 2) -> list[dict[str, Any]]:
    """Probe local OpenCV webcam indices cleanly and release every probe handle immediately."""
    found: list[dict[str, Any]] = []
    use_dshow = sys.platform.startswith("win")
    com_inited = False
    if use_dshow:
        try:
            import ctypes

            ctypes.windll.ole32.CoInitialize(None)
            com_inited = True
        except Exception:
            pass
    try:
        for idx in range(max(1, int(max_index))):
            cap = None
            backend_used = "default"
            try:
                if use_dshow:
                    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                    backend_used = "CAP_DSHOW"
                if (cap is None or not cap.isOpened()) and not use_dshow:
                    if cap is not None:
                        cap.release()
                    cap = cv2.VideoCapture(idx)
                    backend_used = "default"
                if cap is not None and cap.isOpened():
                    ok, frame = cap.read()
                    if ok and validate_frame(frame):
                        found.append(
                            {
                                "index": idx,
                                "name": f"Local Webcam #{idx}",
                                "backend": backend_used,
                                "width": int(frame.shape[1]),
                                "height": int(frame.shape[0]),
                            }
                        )
            except Exception:
                pass
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
    finally:
        if com_inited:
            try:
                import ctypes

                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass
    return found


def _get_ffmpeg_executable() -> str | None:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


class BrowserCompatibleVideoWriter:
    """Writes H.264 MP4 playable in modern browsers via imageio-ffmpeg, with OpenCV fallback."""

    def __init__(self, output_path: str | Path, width: int, height: int, fps: float = 20.0) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dimensions for YUV420p H.264 encoding
        self.width = int(width) if int(width) % 2 == 0 else int(width) - 1
        self.height = int(height) if int(height) % 2 == 0 else int(height) - 1
        self.fps = max(1.0, float(fps))

        self._proc: subprocess.Popen | None = None
        self._cv_writer: cv2.VideoWriter | None = None

        ffmpeg_exe = _get_ffmpeg_executable()
        if ffmpeg_exe:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:.3f}",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except Exception as exc:
                logger.warning("Failed to launch ffmpeg subprocess (%s); falling back to OpenCV.", exc)
                self._proc = None

        if self._proc is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (self.width, self.height)
            )

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
        if not frame_bgr.flags["C_CONTIGUOUS"]:
            frame_bgr = np.ascontiguousarray(frame_bgr)

        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(frame_bgr.tobytes())
            except BrokenPipeError:
                logger.warning("FFmpeg pipe closed unexpectedly while writing %s", self.output_path)
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                _, err = self._proc.communicate(timeout=30)
                if self._proc.returncode != 0:
                    logger.warning(
                        "FFmpeg exited with %s: %s",
                        self._proc.returncode,
                        err.decode("utf-8", errors="ignore")[:300],
                    )
            except Exception as exc:
                logger.warning("Error closing ffmpeg writer: %s", exc)
                self._proc.kill()
            finally:
                self._proc = None

        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def write_video_clip(frames: list[np.ndarray], output_path: str | Path, fps: float = 15.0) -> bool:
    if not frames:
        return False
    h, w = frames[0].shape[:2]
    writer = BrowserCompatibleVideoWriter(output_path, width=w, height=h, fps=fps)
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.close()
    out = Path(output_path)
    return out.exists() and out.stat().st_size > 0


class VideoSource:
    """Safe wrapper over OpenCV VideoCapture for webcams, video files, and RTSP streams."""

    def __init__(self, source: str | int) -> None:
        self.raw_source = source
        self.masked_source = sanitize_source_url(source)
        if isinstance(source, str) and source.strip().isdigit():
            self.capture_target: str | int = int(source.strip())
        else:
            self.capture_target = source

        self.is_live = isinstance(self.capture_target, int) or (
            isinstance(self.capture_target, str)
            and self.capture_target.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
        )
        self.cap: cv2.VideoCapture | None = None
        self.fps: float = 25.0
        self.total_frames: int = 0
        self.width: int = 0
        self.height: int = 0
        self.backend_name: str = "default"

    def open(self) -> bool:
        self.release()
        if isinstance(self.capture_target, int) and sys.platform.startswith("win"):
            try:
                import ctypes

                ctypes.windll.ole32.CoInitialize(None)
            except Exception:
                pass
            cap = cv2.VideoCapture(self.capture_target, cv2.CAP_DSHOW)
            if cap and cap.isOpened():
                self.cap = cap
                self.backend_name = "CAP_DSHOW"
            else:
                if cap is not None:
                    cap.release()
                self.cap = None
                self.backend_name = "CAP_DSHOW"
        else:
            self.cap = cv2.VideoCapture(self.capture_target)
            self.backend_name = "default"

        if not self.cap or not self.cap.isOpened():
            self.release()
            return False

        if self.is_live:
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

        fps_val = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps_val if 1.0 <= fps_val <= 120.0 else 25.0
        self.total_frames = max(0, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return True

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        if self.cap is None:
            return False, None
        ok, frame = self.cap.read()
        if not ok or not validate_frame(frame):
            return False, None
        return True, frame

    def iter_frames(self, max_frames: int | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
        if self.cap is None and not self.open():
            raise RuntimeError(f"Unable to open video source: {self.masked_source}")
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = self.read_frame()
                if not ok or frame is None:
                    break
                ts = idx / max(self.fps, 1.0)
                yield idx, ts, frame
                idx += 1
        finally:
            self.release()

    def release(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
