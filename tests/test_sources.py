from pathlib import Path

import pytest

from sepaudio import sources


def test_is_url() -> None:
    assert sources.is_url("https://example.com/a.mp3")
    assert not sources.is_url("song.wav")


def test_safe_name_drops_punctuation_and_joins_words() -> None:
    assert sources.safe_name("My Test (Video)") == "My-Test-Video"


def test_safe_name_never_returns_an_empty_string() -> None:
    assert sources.safe_name("???") == "untitled"


def test_resolve_uses_a_local_audio_file_in_place(tmp_path: Path) -> None:
    audio = tmp_path / "a song.wav"
    audio.write_bytes(b"")
    source = sources.resolve(str(audio), tmp_path / "work")
    assert source.audio == audio
    assert source.name == "a-song"
    assert not source.fetched
    assert not (tmp_path / "work").exists()


def test_resolve_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        sources.resolve(str(tmp_path / "absent.wav"), tmp_path / "work")
