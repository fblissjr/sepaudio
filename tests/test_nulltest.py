from pathlib import Path

import numpy as np
import pytest
import soundfile

from sepaudio import nulltest

RATE = 22050


def _tone(frequency: float, seconds: float = 0.5) -> np.ndarray:
    """A stereo sine with a whole number of cycles, so different tones are orthogonal."""
    time = np.arange(int(RATE * seconds)) / RATE
    mono = 0.2 * np.sin(2 * np.pi * frequency * time)
    return np.stack([mono, mono])


def _write(path: Path, audio: np.ndarray) -> Path:
    soundfile.write(str(path), audio.T, RATE, subtype="FLOAT")
    return path


def test_stems_that_sum_to_the_mix_null_out(tmp_path: Path) -> None:
    low, high = _tone(220.0), _tone(330.0)
    mix = _write(tmp_path / "mix.wav", low + high)
    stems = [_write(tmp_path / "low.wav", low), _write(tmp_path / "high.wav", high)]
    _, result = nulltest.residual(mix, stems)
    assert result.residual_db < -100
    assert result.gain_db == pytest.approx(0.0, abs=0.01)
    assert result.sample_rate == RATE
    assert result.length_difference == 0


def test_a_missing_stem_is_what_remains(tmp_path: Path) -> None:
    low, high = _tone(220.0), _tone(330.0)
    mix = _write(tmp_path / "mix.wav", low + high)
    difference, result = nulltest.residual(mix, [_write(tmp_path / "low.wav", low)])
    np.testing.assert_allclose(difference, high, atol=1e-6)
    # Two equal, orthogonal tones: removing one leaves half the energy.
    assert result.residual_db == pytest.approx(-3.01, abs=0.05)


def test_a_level_mismatch_is_reported_as_gain(tmp_path: Path) -> None:
    tone = _tone(220.0)
    mix = _write(tmp_path / "mix.wav", tone)
    _, result = nulltest.residual(mix, [_write(tmp_path / "half.wav", 0.5 * tone)])
    assert result.residual_db == pytest.approx(-6.02, abs=0.01)
    assert result.gain_db == pytest.approx(6.02, abs=0.01)
    assert result.matched_residual_db < -100


def test_collect_stems_skips_the_mix_excluded_names_and_other_files(tmp_path: Path) -> None:
    for name in ("mix.wav", "vocals.wav", "instrumental.wav", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    stems = nulltest.collect_stems([tmp_path], mix=tmp_path / "mix.wav", exclude=frozenset({"instrumental"}))
    assert [path.name for path in stems] == ["vocals.wav"]


def test_collect_stems_with_nothing_left_is_an_error(tmp_path: Path) -> None:
    mix = tmp_path / "mix.wav"
    mix.write_bytes(b"")
    with pytest.raises(ValueError, match="no stem files"):
        nulltest.collect_stems([tmp_path], mix=mix)
