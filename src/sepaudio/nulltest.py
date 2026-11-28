"""Null test: what is left of a mix after its stems are subtracted.

The result measures how completely a set of stems accounts for the mix. It says
nothing about which stem a sound landed in, so it compares runs for loss and
added artefacts, not for separation quality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"})


@dataclass(frozen=True)
class NullResult:
    sample_rate: int
    channels: int
    frames: int
    length_difference: int
    """Longest minus shortest input, in frames, before trimming to the shortest."""
    mix_level_db: float
    residual_level_db: float
    residual_db: float
    """Residual energy relative to the mix; more negative means a closer match."""
    gain_db: float
    """Level change to the summed stems that minimises the residual."""
    matched_residual_db: float
    """Residual relative to the mix after applying ``gain_db``."""


def _db(ratio: float) -> float:
    return 10.0 * math.log10(ratio) if ratio > 0 else -math.inf


def _load(path: Path, sample_rate: int | None) -> tuple[np.ndarray, int]:
    """Load audio as float64 shaped (channels, frames), resampling when a rate is given."""
    import librosa

    audio, rate = librosa.load(str(path), sr=sample_rate, mono=False)
    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
    return audio.astype(np.float64), int(rate)


def _match_channels(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if a.shape[0] == b.shape[0]:
        return a, b
    if a.shape[0] == 1:
        return np.repeat(a, b.shape[0], axis=0), b
    if b.shape[0] == 1:
        return a, np.repeat(b, a.shape[0], axis=0)
    raise ValueError(f"channel counts differ and neither is mono: {a.shape[0]} and {b.shape[0]}")


def collect_stems(paths: list[Path], *, mix: Path, exclude: frozenset[str] = frozenset()) -> list[Path]:
    """Expand directories to the audio files inside them, minus the mix and excluded names."""
    mix_resolved = mix.resolve()
    stems: list[Path] = []
    for path in paths:
        candidates = sorted(path.iterdir()) if path.is_dir() else [path]
        for candidate in candidates:
            if not candidate.is_file() or candidate.suffix.lower() not in AUDIO_SUFFIXES:
                continue
            if candidate.resolve() == mix_resolved or candidate.stem in exclude:
                continue
            stems.append(candidate)
    if not stems:
        raise ValueError("no stem files to compare against the mix")
    return stems


def residual(mix: Path, stems: list[Path]) -> tuple[np.ndarray, NullResult]:
    """Subtract the sum of ``stems`` from ``mix``.

    Everything is compared at the sample rate of the first stem, because
    separators resample their input and the stems are what was produced.
    Returns the residual shaped (channels, frames) and the summary.
    """
    total, rate = _load(stems[0], None)
    lengths = [total.shape[1]]
    for path in stems[1:]:
        audio, _ = _load(path, rate)
        total, audio = _match_channels(total, audio)
        frames = min(total.shape[1], audio.shape[1])
        lengths.append(audio.shape[1])
        total = total[:, :frames] + audio[:, :frames]

    mix_audio, _ = _load(mix, rate)
    lengths.append(mix_audio.shape[1])
    mix_audio, total = _match_channels(mix_audio, total)
    frames = min(mix_audio.shape[1], total.shape[1])
    mix_audio, total = mix_audio[:, :frames], total[:, :frames]

    mix_energy = float(np.sum(mix_audio**2))
    if mix_energy == 0.0:
        raise ValueError(f"{mix} is silent; there is nothing to compare")

    difference = mix_audio - total
    total_energy = float(np.sum(total**2))
    gain = float(np.sum(mix_audio * total)) / total_energy if total_energy > 0 else 0.0
    matched = mix_audio - gain * total

    count = mix_audio.size
    result = NullResult(
        sample_rate=rate,
        channels=mix_audio.shape[0],
        frames=frames,
        length_difference=max(lengths) - min(lengths),
        mix_level_db=_db(mix_energy / count),
        residual_level_db=_db(float(np.sum(difference**2)) / count),
        residual_db=_db(float(np.sum(difference**2)) / mix_energy),
        gain_db=2.0 * _db(gain) if gain > 0 else -math.inf,
        matched_residual_db=_db(float(np.sum(matched**2)) / mix_energy),
    )
    return difference, result


def write_residual(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a residual as 32-bit float so quiet content survives."""
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), audio.T.astype(np.float32), sample_rate, subtype="FLOAT")
