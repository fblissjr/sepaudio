"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import math
import shutil
import sys
import tempfile
from pathlib import Path

from . import nulltest, separation, sources


def _out(message: str = "") -> None:
    sys.stdout.write(message + "\n")


def _run_stems(args: argparse.Namespace) -> int:
    out_root = Path(args.output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    options = separation.Options(
        output_format=args.format,
        model_dir=Path(args.model_dir).expanduser() if args.model_dir else None,
        log_level=logging.INFO if args.verbose else logging.WARNING,
    )

    with tempfile.TemporaryDirectory(prefix=".sepaudio-", dir=out_root) as work:
        source = sources.resolve(args.input, Path(work), force_video=args.video)
        track_dir = out_root / source.name
        track_dir.mkdir(parents=True, exist_ok=True)
        audio = source.audio
        if source.fetched:
            # Keep what was downloaded or extracted: it is the reference a null test needs.
            audio = track_dir / f"mix{source.audio.suffix}"
            shutil.move(source.audio, audio)

        if args.model:
            stems = separation.separate(audio, track_dir, model=args.model, options=options)
        elif args.preset:
            stems = separation.separate(audio, track_dir, preset=args.preset, options=options)
        else:
            stems = separation.run_recipe(args.recipe, audio, track_dir, options)

    _out(f"{len(stems)} stems in {track_dir}")
    for name in sorted(stems):
        _out(f"  {name:<16} {stems[name].name}")
    return 0


def _run_nulltest(args: argparse.Namespace) -> int:
    mix = Path(args.mix).expanduser()
    if not mix.is_file():
        raise FileNotFoundError(f"no such file: {mix}")
    stems = nulltest.collect_stems(
        [Path(item).expanduser() for item in args.stems],
        mix=mix,
        exclude=frozenset(args.exclude),
    )
    difference, result = nulltest.residual(mix, stems)

    _out(f"mix        {mix}")
    _out(f"stems      {', '.join(path.stem for path in stems)}")
    seconds = result.frames / result.sample_rate
    _out(f"compared   {seconds:.2f} s at {result.sample_rate} Hz, {result.channels} ch")
    if result.length_difference:
        _out(f"lengths    differ by {result.length_difference} frames; trimmed to the shortest")
    _out(f"mix level  {result.mix_level_db:.2f} dBFS RMS")
    _out(
        f"residual   {result.residual_db:.2f} dB relative to the mix "
        f"({result.residual_level_db:.2f} dBFS RMS)"
    )
    if math.isfinite(result.gain_db):
        _out(
            f"best gain  {result.gain_db:+.2f} dB on the summed stems "
            f"gives {result.matched_residual_db:.2f} dB"
        )
    else:
        _out("best gain  none; the summed stems do not correlate with the mix")
    if args.residual:
        target = Path(args.residual).expanduser()
        nulltest.write_residual(target, difference, result.sample_rate)
        _out(f"wrote      {target}")
    return 0


def _run_recipes(_: argparse.Namespace) -> int:
    for name, recipe in separation.RECIPES.items():
        marker = " (default)" if name == separation.DEFAULT_RECIPE else ""
        source = recipe.model or (f"preset {recipe.preset}" if recipe.preset else "two passes")
        _out(f"{name}{marker}")
        _out(f"  {recipe.summary}")
        _out(f"  {source}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sepaudio", description="Separate audio into stems.")
    parser.add_argument("--verbose", action="store_true", help="show library logs and full tracebacks")
    commands = parser.add_subparsers(dest="command", required=True)

    stems = commands.add_parser("stems", help="separate a file, a video or a URL into stems")
    stems.add_argument("input", help="audio file, video file, or http(s) URL")
    choice = stems.add_mutually_exclusive_group()
    choice.add_argument(
        "-r",
        "--recipe",
        choices=sorted(separation.RECIPES),
        default=separation.DEFAULT_RECIPE,
        help="named model choice; see 'sepaudio recipes' (default: %(default)s)",
    )
    choice.add_argument("-m", "--model", help="any audio-separator model filename, e.g. htdemucs_6s.yaml")
    choice.add_argument("-p", "--preset", help="any audio-separator ensemble preset, e.g. vocal_clean")
    stems.add_argument(
        "-o", "--output-dir", default="stems", help="parent directory for results (default: %(default)s)"
    )
    stems.add_argument(
        "--format",
        choices=list(separation.OUTPUT_FORMATS),
        default="wav",
        help="stem file format (default: %(default)s)",
    )
    stems.add_argument(
        "--model-dir", help=f"where model files are kept (default: {separation.default_model_dir()})"
    )
    stems.add_argument(
        "--video", action="store_true", help="treat a local input as video whatever its extension"
    )
    stems.set_defaults(run=_run_stems)

    null = commands.add_parser("nulltest", help="subtract stems from a mix and report what is left")
    null.add_argument("mix", help="the original mix")
    null.add_argument("stems", nargs="+", help="stem files, or directories of stem files")
    null.add_argument(
        "-x",
        "--exclude",
        action="append",
        default=[],
        metavar="NAME",
        help="stem name to leave out of the sum, without extension; repeatable",
    )
    null.add_argument("--residual", metavar="FILE", help="also write the residual to this WAV file")
    null.set_defaults(run=_run_nulltest)

    recipes = commands.add_parser("recipes", help="list the named recipes")
    recipes.set_defaults(run=_run_recipes)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        if args.verbose:
            raise
        sys.stderr.write(f"error: {error}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
