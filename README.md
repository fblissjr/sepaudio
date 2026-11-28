last updated: 2026-11-27

# sepaudio

Separates an audio file, a video file or a URL into stems. It is a thin wrapper
over [audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
that keeps every stem a model produces, gives the files plain names, and adds a
null test for comparing runs.

## Install

```sh
uv sync
```

`ffmpeg` must be on `PATH` for URLs and video files. The Python version and
every direct dependency are pinned in `pyproject.toml`; the comments there
explain the two that are held below their latest release.

## Separate

```sh
uv run sepaudio stems song.wav
uv run sepaudio stems clip.mp4 --recipe four
uv run sepaudio stems "https://example.com/track" --recipe vocals -o out
```

Results go to `stems/<track>/<stem>.wav`. For a URL or a video, the audio that
was downloaded or extracted is kept beside the stems as `mix.wav`.

Stems are written as 44.1 kHz stereo whatever the input was, and all stems of
a run carry the same gain, so any of them can be summed.

- WAV stems are 32-bit float at the level of the input. A stem of a limited
  master can peak above the master, so a stem may pass full scale; nothing is
  clipped.
- `--format flac` writes 24-bit FLAC, which cannot hold such a stem. When one
  would pass full scale, every stem of the run is lowered by the same amount
  and the tool prints that amount.

### Recipes

A recipe is a name for a model or an ensemble preset. `uv run sepaudio recipes`
prints the model behind each one.

| Recipe | Stems |
|---|---|
| `six` (default) | vocals, drums, bass, guitar, piano, other |
| `four` | vocals, drums, bass, other |
| `vocals` | vocals, instrumental; ensemble tuned for the vocal |
| `instrumental` | vocals, instrumental; ensemble tuned for the instrumental |
| `karaoke` | vocals, instrumental; ensemble for lead vocal removal |
| `drumkit` | kick, snare, toms, hh, ride, crash; give it a drums stem |
| `cascade` | the `vocals` recipe, then `six` on its instrumental |

`cascade` writes `vocals`, `instrumental`, the five instrument stems, and
`vocals_residual`, which is what the second pass still heard as vocals in the
instrumental.

Anything else in the audio-separator catalog works by name:

```sh
uv run sepaudio stems song.wav --model htdemucs_6s.yaml
uv run sepaudio stems song.wav --preset vocal_clean
uv run audio-separator --list_models
uv run audio-separator --list_presets
```

## Null test

```sh
uv run sepaudio nulltest song.wav stems/song
uv run sepaudio nulltest song.wav stems/song --exclude instrumental --residual residual.wav
```

Sums the stems, subtracts them from the mix, and reports how much is left,
relative to the mix. It also reports the level change to the summed stems that
would minimise the residual, so a gain mismatch is not mistaken for lost audio.
`--residual` writes what is left to a file for listening.

The stems can be files or directories, from this tool or any other. Everything
is compared at the sample rate of the first stem, and a `mix` file inside a
stems directory is skipped.

Given only the stems to drop, the residual is the mix without them:

```sh
uv run sepaudio nulltest song.wav stems/song/drums.wav stems/song/other.wav --residual no-drums.wav
```

A low residual means the stems account for the whole mix. It does not say the
right sound landed in the right stem, so use it to compare runs for loss and
added artefacts, and listen for the rest. A vocals and instrumental pair can
null almost completely only because one was made by subtracting the other from
the mix, which says nothing about either. With `cascade`, exclude
`instrumental`, since the instrument stems already cover it.

## Models

Model files are downloaded on first use and are large. `uv run sepaudio stems
--help` shows the directory they go to; `--model-dir` or the
`AUDIO_SEPARATOR_MODEL_DIR` variable changes it. The models are trained by
third parties and carry their own licences.

`uv run audio-separator --env_info` reports whether GPU acceleration was found.
