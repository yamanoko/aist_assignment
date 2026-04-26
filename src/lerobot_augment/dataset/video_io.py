"""Video I/O backed by ``imageio[ffmpeg]``.

We pin to the imageio + imageio-ffmpeg combination because it ships its own
ffmpeg binary, which means the same Python code runs on Windows, Linux, and
macOS without asking the user to install ffmpeg system-wide.

All pixel arrays are NumPy ``uint8`` in RGB order (H, W, 3). Reading is
streamed (lazy) so we never hold an entire decoded video in memory at once.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


@dataclass(frozen=True, slots=True)
class VideoMeta:
    fps: float
    width: int
    height: int
    nframes: int  # may be -1 if the container doesn't expose a count


def read_video_meta(path: Path) -> VideoMeta:
    """Cheap probe: open, read header metadata, close."""
    with imageio.get_reader(path, format="ffmpeg") as reader:
        meta = reader.get_meta_data()
        try:
            nframes = reader.count_frames()
        except Exception:
            nframes = int(meta.get("nframes", -1) or -1)
    fps = float(meta.get("fps", 0.0) or 0.0)
    size = meta.get("size", (0, 0))
    width, height = int(size[0]), int(size[1])
    return VideoMeta(fps=fps, width=width, height=height, nframes=nframes)


def read_video_frames(path: Path) -> Iterator[np.ndarray]:
    """Yield decoded frames one at a time as ``uint8`` RGB arrays."""
    with imageio.get_reader(path, format="ffmpeg") as reader:
        for frame in reader:
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)
            yield arr


def read_all_frames(path: Path) -> list[np.ndarray]:
    """Decode every frame into a list. Use only for short videos / tests."""
    return list(read_video_frames(path))


def write_video_frames(
    path: Path,
    frames: Iterable[np.ndarray],
    *,
    fps: float,
    codec: str = "libx264",
    quality: int | None = None,
    macro_block_size: int = 16,
) -> int:
    """Encode *frames* into an MP4 at *path*. Returns the number of frames written.

    Parameters
    ----------
    fps:
        Output frames-per-second; should match the source video so the new mp4
        sits inside an unmodified LeRobot episode timeline.
    codec:
        Defaults to libx264. Same codec on Win/Linux because we use the
        bundled imageio-ffmpeg binary.
    quality:
        imageio quality knob (0-10, higher is better). When None we let imageio
        pick its default (which uses CRF ~23 internally).
    macro_block_size:
        x264 requires width/height divisible by 16; imageio handles padding for
        us when this is set. Pass 1 to disable padding entirely.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    writer_kwargs: dict[str, object] = {
        "fps": fps,
        "codec": codec,
        "macro_block_size": macro_block_size,
    }
    if quality is not None:
        writer_kwargs["quality"] = quality

    count = 0
    with imageio.get_writer(path, format="ffmpeg", **writer_kwargs) as writer:
        for frame in frames:
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)
            writer.append_data(arr)
            count += 1
    return count
