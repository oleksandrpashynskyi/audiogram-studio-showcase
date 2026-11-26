"""Encoding: frames and the mastered soundtrack into a delivery MP4.

Quality-targeted rather than bitrate-targeted: NVENC constant quality with
spatial and temporal adaptive quantisation (or x264 CRF on the CPU), High
profile, a two-second keyframe interval so players and the Studio scrub
quickly, and correct BT.709 colour — the RGB frames are converted with the
BT.709 matrix to studio range and the stream is tagged so every player
shows the colours that were composed. Audio is AAC at 192 kb/s, 48 kHz.

Frames are produced on worker threads and written in order through a
bounded window; ffmpeg is always reaped, whether the encode finishes, fails
or is cancelled.
"""
from __future__ import annotations

import contextlib
import os
import subprocess
import tempfile
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING

import numpy as np

from ..engine_config_type import EngineConfig

if TYPE_CHECKING:
    from concurrent.futures import Future


@dataclass(frozen=True)
class VideoCodec:
    name: str
    args: tuple[str, ...]


def video_codec(name: str, preset: str | None, cfg: EngineConfig) -> VideoCodec:
    """Encoder settings for the detected H.264 encoder."""
    if name == "h264_nvenc":
        args = ("-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "19", "-b:v", "0",
                "-maxrate", "30M", "-bufsize", "60M", "-spatial-aq", "1",
                "-temporal-aq", "1", "-rc-lookahead", "20", "-bf", "3",
                "-profile:v", "high")
        return VideoCodec(name, args)
    if name == "h264_qsv":
        return VideoCodec(name, ("-preset", "medium", "-global_quality", "21",
                                 "-profile:v", "high"))
    if name == "h264_videotoolbox":
        return VideoCodec(name, ("-b:v", str(cfg.get("bitrate", "8000k")),
                                 "-profile:v", "high"))
    return VideoCodec(name, ("-preset", str(preset or cfg.get("preset") or "slow"),
                             "-crf", "18", "-profile:v", "high"))


def ffmpeg_command(*, width: int, height: int, fps: int, codec: VideoCodec,
                   audio_path: str | None, output_path: str) -> list[str]:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
           "-framerate", str(fps), "-i", "-"]
    if audio_path is not None:
        cmd += ["-i", audio_path]
    cmd += ["-map", "0:v"]
    if audio_path is not None:
        cmd += ["-map", "1:a"]
    # Convert with the BT.709 matrix to studio range, then tag the frames so
    # the encoder writes complete colour metadata into the stream.
    cmd += ["-vf", ("scale=out_color_matrix=bt709:out_range=tv:"
                    "flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p,"
                    "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"),
            "-c:v", codec.name, *codec.args, "-g", str(2 * int(fps)),
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
            "-fps_mode", "passthrough"]
    if audio_path is not None:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    cmd += ["-movflags", "+faststart", output_path]
    return cmd


@dataclass(frozen=True)
class VideoOut:
    """The video file an encode makes: its frame size and rate, the encoder,
    the sound muxed in (None: frames only) and where it is written."""
    width: int
    height: int
    fps: int
    codec: VideoCodec
    audio_path: str | None
    output_path: str


def encode_frames(frame_at: Callable[[int], np.ndarray], out: VideoOut, *, frame_count: int,
                  parallel: tuple[int, int], workers: int, check_cancelled: Callable[[str], None],
                  report: Callable[[float], None] | None = None) -> None:
    """Stream `frame_count` frames to ffmpeg, into `out`.

    Frames in the `parallel` [first, last) range come from `workers` threads
    (`frame_at` must be safe to call concurrently there); the rest are made
    on this thread, in order.
    """
    cmd = ffmpeg_command(width=out.width, height=out.height, fps=out.fps, codec=out.codec,
                         audio_path=out.audio_path, output_path=out.output_path)
    fd, stderr_path = tempfile.mkstemp(suffix=".log", prefix="studio_encode_")
    os.close(fd)
    # stderr goes to a file: a pipe nobody reads could fill and deadlock.
    sink = Path(stderr_path).open("wb")  # noqa: SIM115 - closed by _close_encoder, whatever happens
    proc = None
    try:
        check_cancelled("before encoder start")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=sink)
        sink.close()

        written = 0
        every = max(1, frame_count // 100)
        width, height = out.width, out.height

        def emit(frame: np.ndarray, index: int) -> None:
            nonlocal written
            check_cancelled(f"frame {index} emission")
            if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                raise RuntimeError(f"[Render] Frame {index} has shape {frame.shape} "
                                   f"{frame.dtype}; expected ({height}, {width}, 3) uint8")
            if not frame.flags["C_CONTIGUOUS"]:
                frame = np.ascontiguousarray(frame)
            proc.stdin.write(memoryview(frame).cast("B"))  # type: ignore[union-attr]  # opened with stdin=PIPE
            written += 1
            if report is not None and written % every == 0:
                report(written / max(1, frame_count))

        try:
            _emit_frames(frame_at, emit, parallel, frame_count, workers, check_cancelled)
        except BrokenPipeError as exc:
            proc.wait()
            raise RuntimeError(f"[Render] The encoder stopped unexpectedly: {_stderr_text(stderr_path)}") from exc
        with contextlib.suppress(BrokenPipeError, OSError):
            proc.stdin.close()  # type: ignore[union-attr]  # opened with stdin=PIPE
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"[Render] The encoder ({out.codec.name}) failed with exit code "
                               f"{proc.returncode}: {_stderr_text(stderr_path)}")
    finally:
        _close_encoder(proc, sink, stderr_path)


def _stderr_text(stderr_path: str) -> str:
    """What the encoder wrote to its log (encode_frames)."""
    try:
        with Path(stderr_path).open("rb") as fh:
            return fh.read().decode("utf-8", "replace").strip()
    except OSError:
        return "(encoder output unavailable)"


def _emit_frames(frame_at: Callable[[int], np.ndarray], emit: Callable[[np.ndarray, int], None],
                 parallel: tuple[int, int], frame_count: int, workers: int,
                 check_cancelled: Callable[[str], None]) -> None:
    """Emit every frame in order; those in the `parallel` range come from
    `workers` threads through a bounded window (encode_frames)."""
    first, last = parallel
    first, last = max(0, min(first, frame_count)), max(0, min(last, frame_count))
    for index in range(first):
        emit(frame_at(index), index)
    if workers <= 1 or last <= first:
        for index in range(first, last):
            emit(frame_at(index), index)
    else:
        window = max(2, workers * 2)
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="studio-frame")
        pending: deque[tuple[int, Future[np.ndarray]]] = deque()
        try:
            submit = first
            while submit < min(first + window, last):
                pending.append((submit, pool.submit(frame_at, submit)))
                submit += 1
            while pending:
                index, future = pending.popleft()
                emit(future.result(), index)
                if submit < last:
                    check_cancelled(f"frame {submit} submission")
                    pending.append((submit, pool.submit(frame_at, submit)))
                    submit += 1
        finally:
            for _, future in pending:
                future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
    for index in range(max(first, last), frame_count):
        emit(frame_at(index), index)


def _close_encoder(proc: subprocess.Popen[bytes] | None, sink: IO[bytes], stderr_path: str) -> None:
    """Always reap ffmpeg and remove its log (encode_frames)."""
    if not sink.closed:
        sink.close()
    if proc is not None:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:  # noqa: BLE001, S110 - cleanup boundary
            pass
        if proc.poll() is None:
            for stop in (proc.terminate, proc.kill):
                try:
                    stop()
                    proc.wait(timeout=5)
                except Exception:  # noqa: BLE001, S110 - cleanup boundary
                    pass
                if proc.poll() is not None:
                    break
    with contextlib.suppress(OSError):
        Path(stderr_path).unlink()
