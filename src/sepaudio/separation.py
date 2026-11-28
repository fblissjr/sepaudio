"""Stem separation through the audio-separator library."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

_log = logging.getLogger(__name__)

SIX_STEM_MODEL = "BS-Roformer-SW.ckpt"
VOCAL_PRESET = "vocal_balanced"
OUTPUT_FORMATS = ("wav", "flac")

# The library scales down any stem whose peak passes full scale, each stem by
# its own amount, and the stems of a limited master do peak above the master.
# Stems scaled that way no longer sum to the input. So the input is lowered to
# this peak before separation and the stems are raised by the same amount
# afterwards. Reasoned, not tuned: it leaves room for a stem four times the
# peak of the mix.
HEADROOM_PEAK = 0.25

# A stem the library has scaled down peaks at its threshold, which is set to
# full scale here.
_RESCALED_PEAK = 0.9999
# The largest sample a fixed-point file of 16 bits or more can hold.
_FIXED_POINT_CEILING = 1.0 - 2.0**-15


@dataclass(frozen=True)
class Recipe:
    """A named choice of model or ensemble preset."""

    summary: str
    model: str | None = None
    preset: str | None = None
    cascade: bool = False


RECIPES: dict[str, Recipe] = {
    "six": Recipe("vocals, drums, bass, guitar, piano, other in one pass", model=SIX_STEM_MODEL),
    "four": Recipe("vocals, drums, bass, other (Demucs)", model="htdemucs_ft.yaml"),
    "vocals": Recipe("vocals and instrumental, tuned for the vocal", preset=VOCAL_PRESET),
    "instrumental": Recipe(
        "vocals and instrumental, tuned for the instrumental",
        preset="instrumental_clean",
    ),
    "karaoke": Recipe("lead vocal against everything else", preset="karaoke"),
    "drumkit": Recipe(
        "kick, snare, toms, hi-hat, ride, crash; give it a drums stem",
        model="MDX23C-DrumSep-aufr33-jarredou.ckpt",
    ),
    "cascade": Recipe(
        "vocal preset first, then the six-stem model on the instrumental",
        cascade=True,
    ),
}
DEFAULT_RECIPE = "six"

# audio-separator names its outputs "<input>_(<Stem>)_<model>.<ext>". The stem
# tag is the last parenthesised group that sits between underscores; no model
# filename in its catalog contains parentheses.
_STEM_TAG = re.compile(r"(?<=_)\(([^)]+)\)(?=_)")


def stem_name(filename: str) -> str:
    """Return the lower-case stem label carried by an audio-separator output name."""
    tags = _STEM_TAG.findall(filename)
    label = tags[-1] if tags else Path(filename).stem
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "stem"


def default_model_dir() -> Path:
    """Where model files are kept between runs."""
    configured = os.environ.get("AUDIO_SEPARATOR_MODEL_DIR")
    if configured:
        return Path(configured).expanduser()
    cache_home = os.environ.get("XDG_CACHE_HOME")
    base = Path(cache_home).expanduser() if cache_home else Path.home() / ".cache"
    return base / "audio-separator-models"


@dataclass(frozen=True)
class Options:
    """Settings shared by every pass of a run."""

    output_format: str = "wav"
    model_dir: Path | None = None
    headroom: float = HEADROOM_PEAK
    """Peak the input is lowered to before separation; see ``HEADROOM_PEAK``."""
    log_level: int = logging.WARNING

    def __post_init__(self) -> None:
        if self.output_format not in OUTPUT_FORMATS:
            known = ", ".join(OUTPUT_FORMATS)
            raise ValueError(f"output format must be one of {known}; got {self.output_format!r}")
        if not 0.0 < self.headroom <= 1.0:
            raise ValueError(f"headroom must be above 0 and at most 1; got {self.headroom}")


DEFAULT_OPTIONS = Options()


class _DropWriterNotice(logging.Filter):
    """Drop the notice the library logs at warning level for every stem it writes with soundfile."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.getMessage() != "Using soundfile for writing."


_DROP_WRITER_NOTICE = _DropWriterNotice()


def _peak(samples: np.ndarray) -> float:
    return float(np.max(np.abs(samples))) if samples.size else 0.0


def headroom_gain(peak: float, ceiling: float) -> float:
    """Gain that brings ``peak`` down to ``ceiling``; 1.0 when it is already at or under it."""
    return min(1.0, ceiling / peak) if peak > 0.0 else 1.0


def _with_headroom(audio: Path, work: Path, headroom: float) -> tuple[Path, float]:
    """Write a float copy of ``audio`` peaking at or under ``headroom``; return it and the gain applied."""
    import librosa

    samples, rate = librosa.load(str(audio), sr=None, mono=False)
    gain = headroom_gain(_peak(samples), headroom)
    prepared = work / "input.wav"
    soundfile.write(str(prepared), (samples * gain).T, int(rate), subtype="FLOAT")
    return prepared, gain


def _separate_float(
    audio: Path,
    dest: Path,
    *,
    model: str | None,
    preset: str | None,
    options: Options,
) -> dict[str, Path]:
    """Run one model or preset; return 32-bit float WAV stems in ``dest`` at the level of ``audio``."""
    from audio_separator.separator import Separator

    dest.mkdir(parents=True, exist_ok=True)
    models = (options.model_dir or default_model_dir()).expanduser()
    models.mkdir(parents=True, exist_ok=True)
    # The library reads this variable in preference to its model_file_dir
    # argument, so both are set to the same directory.
    os.environ["AUDIO_SEPARATOR_MODEL_DIR"] = str(models)

    work = Path(tempfile.mkdtemp(prefix=".sepaudio-", dir=dest))
    try:
        prepared, gain = _with_headroom(audio, work, options.headroom)
        raw = work / "raw"
        # The soundfile writer keeps the float format of the prepared input;
        # the default writer converts every stem to 16 bits.
        separator = Separator(
            output_dir=str(raw),
            output_format="WAV",
            model_file_dir=str(models),
            normalization_threshold=1.0,
            use_soundfile=True,
            ensemble_preset=preset,
            log_level=options.log_level,
        )
        separator.logger.addFilter(_DROP_WRITER_NOTICE)
        if preset is not None:
            separator.load_model()
        else:
            separator.load_model(model_filename=model)

        stems: dict[str, Path] = {}
        for produced in separator.separate(str(prepared)):
            # Single models return names relative to the output directory;
            # ensembles return absolute paths.
            source = Path(produced) if os.path.isabs(produced) else raw / produced
            name = stem_name(source.name)
            samples, rate = soundfile.read(str(source), dtype="float32", always_2d=True)
            if _peak(samples) >= _RESCALED_PEAK:
                raise RuntimeError(
                    f"the {name} stem reached full scale during separation, where the library scales it "
                    f"on its own and the stems stop summing to the input; lower Options.headroom "
                    f"(now {options.headroom})"
                )
            destination = dest / f"{name}.wav"
            soundfile.write(str(destination), samples / gain, rate, subtype="FLOAT")
            stems[name] = destination
        if not stems:
            raise RuntimeError(f"separation produced no output for {audio}")
        return stems
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _finish(stems: dict[str, Path], out_dir: Path, output_format: str) -> dict[str, Path]:
    """Move float stems into ``out_dir`` as ``<stem>.<format>``, all at one gain.

    WAV keeps them as 32-bit float at the level of the input, so a stem may
    pass full scale. FLAC is fixed point: if any stem passes full scale, every
    stem is lowered by the same amount and that amount is logged.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    finished: dict[str, Path] = {}
    if output_format == "wav":
        for name, source in stems.items():
            finished[name] = out_dir / f"{name}.wav"
            shutil.move(source, finished[name])
        return finished

    peak = max(_peak(soundfile.read(str(source), dtype="float32")[0]) for source in stems.values())
    gain = headroom_gain(peak, _FIXED_POINT_CEILING)
    if gain < 1.0:
        _log.warning(
            "a stem passes full scale, which %s cannot store; every stem was lowered by %.2f dB",
            output_format.upper(),
            -20.0 * math.log10(gain),
        )
    for name, source in stems.items():
        samples, rate = soundfile.read(str(source), dtype="float32", always_2d=True)
        finished[name] = out_dir / f"{name}.{output_format}"
        soundfile.write(str(finished[name]), samples * gain, rate, subtype="PCM_24")
    return finished


def separate(
    audio: Path,
    out_dir: Path,
    *,
    model: str | None = None,
    preset: str | None = None,
    options: Options = DEFAULT_OPTIONS,
) -> dict[str, Path]:
    """Separate one file with one model or one ensemble preset.

    Every stem the model produces is kept, as ``<out_dir>/<stem>.<ext>``, and
    all of them carry the same gain, so any of them can be summed. An existing
    file of the same name is replaced. Returns stem name to path.
    """
    if (model is None) == (preset is None):
        raise ValueError("give exactly one of model or preset")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sepaudio-", dir=out_dir) as staging:
        stems = _separate_float(audio, Path(staging), model=model, preset=preset, options=options)
        return _finish(stems, out_dir, options.output_format)


def cascade(audio: Path, out_dir: Path, options: Options = DEFAULT_OPTIONS) -> dict[str, Path]:
    """Split vocals from the instrumental, then split the instrumental six ways.

    The second pass also returns whatever it still hears as vocals in the
    instrumental; that file is kept as ``vocals_residual``. The stems that sum
    back to the input are all of them except ``instrumental``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sepaudio-", dir=out_dir) as staging:
        stems = _separate_float(
            audio, Path(staging) / "first", model=None, preset=VOCAL_PRESET, options=options
        )
        instrumental = stems.get("instrumental")
        if instrumental is None:
            raise RuntimeError(f"preset {VOCAL_PRESET} returned no instrumental stem; got {sorted(stems)}")
        parts = _separate_float(
            instrumental, Path(staging) / "second", model=SIX_STEM_MODEL, preset=None, options=options
        )
        for name, path in parts.items():
            stems["vocals_residual" if name == "vocals" else name] = path
        return _finish(stems, out_dir, options.output_format)


def run_recipe(name: str, audio: Path, out_dir: Path, options: Options = DEFAULT_OPTIONS) -> dict[str, Path]:
    """Run a named recipe from ``RECIPES``."""
    recipe = RECIPES[name]
    if recipe.cascade:
        return cascade(audio, out_dir, options)
    return separate(audio, out_dir, model=recipe.model, preset=recipe.preset, options=options)
