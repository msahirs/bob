"""Write videos with ffmpeg, which has to be on PATH. No encoder library needed."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH; cannot write video")


def encode_image_sequence(frame_dir: Path, output_path: Path, fps: int) -> None:
    """Encode frame_00000.png, frame_00001.png, ... from a directory."""
    require_ffmpeg()
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(fps),
         "-i", str(frame_dir / "frame_%05d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
         str(output_path)],
        check=True,
    )


def encode_frames(
    frames: Iterable[np.ndarray], output_path: Path, fps: int, *,
    count: int, report_every: int,
) -> None:
    """Pipe (h, w, 3) uint8 RGB frames, all of one size, to ffmpeg.

    h264 with yuv420p needs even dimensions, so an odd last row or column is
    cropped rather than letting ffmpeg fail on it.
    """
    require_ffmpeg()
    encoder = None
    try:
        for index, frame in enumerate(frames, start=1):
            if encoder is None:
                height, width = (size - size % 2 for size in frame.shape[:2])
                print(f"encoding {count} frames at {width}x{height}, "
                      f"{fps} fps -> {output_path}")
                encoder = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error",
                     "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                     "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                     "-crf", "18", str(output_path)],
                    stdin=subprocess.PIPE,
                )
            encoder.stdin.write(
                np.ascontiguousarray(frame[:height, :width]).tobytes()
            )
            if index % report_every == 0:
                print(f"  {index}/{count}", flush=True)
    finally:
        if encoder is not None:
            encoder.stdin.close()
            encoder.wait()
    if encoder.returncode != 0:
        raise SystemExit(f"ffmpeg exited with {encoder.returncode}")
    print(f"wrote {output_path}")
