from pathlib import Path

import numpy as np
import pytest
import soundfile

from sepaudio import separation

RATE = 22050


def _tone(peak: float) -> np.ndarray:
    """Half a second of stereo sine, shaped (frames, channels), whose largest sample is ``peak``."""
    time = np.arange(RATE // 2) / RATE
    mono = np.sin(2 * np.pi * 220.0 * time)
    mono = peak * mono / np.max(np.abs(mono))
    return np.stack([mono, mono], axis=1).astype(np.float32)


def _write(path: Path, audio: np.ndarray) -> Path:
    soundfile.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def _read(path: Path) -> np.ndarray:
    return soundfile.read(str(path), dtype="float32", always_2d=True)[0]


def _peak(audio: np.ndarray) -> float:
    return float(np.max(np.abs(audio)))


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("song_(Vocals)_BS-Roformer-SW.wav", "vocals"),
        ("song_(Instrumental)_preset_vocal_balanced.wav", "instrumental"),
        ("My Song_(Live)_(Drums)_htdemucs_ft.flac", "drums"),
        ("clip_(hh)_MDX23C-DrumSep-aufr33-jarredou.wav", "hh"),
        ("no-tag.wav", "no_tag"),
    ],
)
def test_stem_name(filename: str, expected: str) -> None:
    assert separation.stem_name(filename) == expected


def test_separate_needs_exactly_one_of_model_or_preset(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        separation.separate(tmp_path / "x.wav", tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        separation.separate(tmp_path / "x.wav", tmp_path, model="a.ckpt", preset="b")


def test_default_model_dir_prefers_the_library_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUDIO_SEPARATOR_MODEL_DIR", str(tmp_path))
    assert separation.default_model_dir() == tmp_path


def test_default_model_dir_falls_back_to_the_cache_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("AUDIO_SEPARATOR_MODEL_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert separation.default_model_dir() == tmp_path / "audio-separator-models"


def test_every_recipe_is_one_model_one_preset_or_the_cascade() -> None:
    for name, recipe in separation.RECIPES.items():
        chosen = [recipe.model is not None, recipe.preset is not None, recipe.cascade]
        assert sum(chosen) == 1, name
    assert separation.DEFAULT_RECIPE in separation.RECIPES


@pytest.mark.parametrize(("peak", "expected"), [(0.0, 1.0), (0.1, 1.0), (0.25, 1.0), (1.0, 0.25)])
def test_headroom_gain_only_ever_lowers(peak: float, expected: float) -> None:
    assert separation.headroom_gain(peak, 0.25) == pytest.approx(expected)


def test_options_reject_an_unknown_format_and_a_headroom_out_of_range() -> None:
    with pytest.raises(ValueError, match="output format"):
        separation.Options(output_format="mp3")
    with pytest.raises(ValueError, match="headroom"):
        separation.Options(headroom=0.0)


def test_a_loud_input_is_lowered_to_the_headroom_and_the_gain_undoes_it(tmp_path: Path) -> None:
    loud = _tone(0.8)
    prepared, gain = separation._with_headroom(_write(tmp_path / "loud.wav", loud), tmp_path, 0.25)
    lowered = _read(prepared)
    assert _peak(lowered) == pytest.approx(0.25, rel=1e-4)
    np.testing.assert_allclose(lowered / gain, loud, atol=1e-6)


def test_a_quiet_input_keeps_its_level(tmp_path: Path) -> None:
    quiet = _tone(0.1)
    prepared, gain = separation._with_headroom(_write(tmp_path / "quiet.wav", quiet), tmp_path, 0.25)
    assert gain == 1.0
    np.testing.assert_allclose(_read(prepared), quiet, atol=1e-6)


def _staged_stems(tmp_path: Path) -> dict[str, Path]:
    staging = tmp_path / "staging"
    staging.mkdir()
    return {
        "drums": _write(staging / "drums.wav", _tone(1.3)),
        "bass": _write(staging / "bass.wav", _tone(0.4)),
    }


def test_wav_stems_keep_a_level_above_full_scale(tmp_path: Path) -> None:
    finished = separation._finish(_staged_stems(tmp_path), tmp_path / "out", "wav")
    assert soundfile.info(str(finished["drums"])).subtype == "FLOAT"
    assert _peak(_read(finished["drums"])) == pytest.approx(1.3, rel=1e-4)
    assert _peak(_read(finished["bass"])) == pytest.approx(0.4, rel=1e-4)


def test_flac_stems_are_lowered_by_one_shared_gain(tmp_path: Path) -> None:
    finished = separation._finish(_staged_stems(tmp_path), tmp_path / "out", "flac")
    drums, bass = _peak(_read(finished["drums"])), _peak(_read(finished["bass"]))
    assert finished["drums"].suffix == ".flac"
    assert drums <= 1.0
    # Both stems moved by the same factor, so their balance is unchanged.
    assert drums / 1.3 == pytest.approx(bass / 0.4, rel=1e-4)


def test_flac_stems_under_full_scale_are_not_touched(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    stems = {"bass": _write(staging / "bass.wav", _tone(0.4))}
    finished = separation._finish(stems, tmp_path / "out", "flac")
    assert _peak(_read(finished["bass"])) == pytest.approx(0.4, rel=1e-4)
