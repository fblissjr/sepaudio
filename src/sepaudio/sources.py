"""Turn a URL, a video file or an audio file into a local audio file."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

VIDEO_SUFFIXES = frozenset({".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm", ".m4v"})


@dataclass(frozen=True)
class Source:
    """An input resolved to a file on disk."""

    audio: Path
    name: str
    fetched: bool
    """True when the audio was downloaded or extracted into the work directory."""


def is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def safe_name(name: str) -> str:
    """Reduce a title to characters that are safe in a file or directory name."""
    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"[-\s]+", "-", name).strip("-")
    return name or "untitled"


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found on PATH; it is needed for URLs and video files")
    return ffmpeg


def download_audio(url: str, work_dir: Path) -> Source:
    """Download the best audio stream of a URL and convert it to WAV."""
    import yt_dlp

    _require_ffmpeg()
    work_dir.mkdir(parents=True, exist_ok=True)
    with yt_dlp.YoutubeDL(
        {
            "format": "bestaudio/best",
            "outtmpl": str(work_dir / "download.%(ext)s"),
            "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
        }
    ) as downloader:
        info = downloader.extract_info(url, download=True)
    audio = work_dir / "download.wav"
    if not audio.is_file():
        raise RuntimeError(f"yt-dlp finished but {audio.name} is missing in {work_dir}")
    title = (info or {}).get("title") or (info or {}).get("id") or "download"
    return Source(audio=audio, name=safe_name(str(title)), fetched=True)


def extract_audio(video: Path, work_dir: Path) -> Source:
    """Write the audio track of a video file to WAV at its own rate and channel count."""
    ffmpeg = _require_ffmpeg()
    work_dir.mkdir(parents=True, exist_ok=True)
    audio = work_dir / "extracted.wav"
    command = [ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-vn", "-c:a", "pcm_s16le", str(audio)]
    subprocess.run(command, check=True)
    return Source(audio=audio, name=safe_name(video.stem), fetched=True)


def resolve(source: str, work_dir: Path, *, force_video: bool = False) -> Source:
    """Resolve a URL or a local path to an audio file.

    A local audio file is used in place. URLs and video files produce a WAV in
    ``work_dir``, which the caller owns.
    """
    if is_url(source):
        return download_audio(source, work_dir)
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    if force_video or path.suffix.lower() in VIDEO_SUFFIXES:
        return extract_audio(path, work_dir)
    return Source(audio=path, name=safe_name(path.stem), fetched=False)
