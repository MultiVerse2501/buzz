import pytest

from buzz.cli import CommandLineDiarizer, DEFAULT_DIARIZER
from buzz.transcriber import (
    diarizer_nemotron_npu,
    diarizer_sortformer_npu,
    speaker_diarization_npu,
)
from buzz.widgets.transcriber.speaker_identification_options_widget import (
    DIARIZERS,
)


def test_diarizer_choices_include_all_npu_backends():
    assert DEFAULT_DIARIZER == "msdd"
    expected = ("msdd", "nemotron", "sortformer")
    assert DIARIZERS == expected
    assert tuple(d.value for d in CommandLineDiarizer) == expected


def test_create_diarizer_unknown_raises():
    with pytest.raises(RuntimeError, match="no NPU implementation"):
        speaker_diarization_npu.create_diarizer("unknown-diarizer")


@pytest.mark.parametrize("name", ["msdd", "nemotron", "sortformer"])
def test_create_diarizer_returns_none_when_disabled(monkeypatch, name):
    monkeypatch.setenv("BUZZ_DIARIZER_NPU", "0")
    monkeypatch.setattr(speaker_diarization_npu, "_ensure_assets", lambda: None)
    assert speaker_diarization_npu.create_diarizer(name) is None


def test_nemotron_is_available_checks_required_files(monkeypatch, tmp_path):
    monkeypatch.setenv("BUZZ_DIARIZER_NPU", "1")
    monkeypatch.setenv("BUZZ_NEMOTRON_NPU_DIR", str(tmp_path))
    monkeypatch.setattr("buzz.npu_capability.detected_chipset", lambda: "x2-elite")

    assert not diarizer_nemotron_npu.is_available()
    for fname in diarizer_nemotron_npu.ASSET_FILES:
        (tmp_path / fname).write_bytes(b"stub")
    assert diarizer_nemotron_npu.is_available()


def test_sortformer_is_available_checks_required_files(monkeypatch, tmp_path):
    monkeypatch.setenv("BUZZ_DIARIZER_NPU", "1")
    sf_dir = tmp_path / "sf"
    sf_dir.mkdir()
    cold_dir = tmp_path / "cold"
    cold_dir.mkdir()

    monkeypatch.setenv("BUZZ_SORTFORMER_V2_NPU_DIR", str(sf_dir))
    monkeypatch.setenv("BUZZ_SORTFORMER_V2_COLDSTART_DIR", str(cold_dir))
    monkeypatch.setattr("buzz.npu_capability.detected_chipset", lambda: "x2-elite")

    assert not diarizer_sortformer_npu.is_available()
    (sf_dir / "model.onnx").write_bytes(b"stub")
    (sf_dir / "model.bin").write_bytes(b"stub")
    assert not diarizer_sortformer_npu.is_available()
    (cold_dir / "model.onnx").write_bytes(b"stub")
    (cold_dir / "model.bin").write_bytes(b"stub")
    assert diarizer_sortformer_npu.is_available()


def test_placeholder_asset_rows_skip_download(monkeypatch, tmp_path):
    monkeypatch.setenv("BUZZ_DIARIZER_NPU", "1")
    monkeypatch.setenv("BUZZ_NEMOTRON_NPU_DIR", str(tmp_path / "nem"))
    monkeypatch.setenv("BUZZ_SORTFORMER_V2_NPU_DIR", str(tmp_path / "sf2"))
    monkeypatch.setattr("buzz.npu_capability.detected_chipset", lambda: "x-elite")

    def _forbid_download(*args, **kwargs):
        raise AssertionError("Placeholder rows must not attempt network download")

    monkeypatch.setattr("buzz.model_loader.download_npu_asset_zip", _forbid_download)
    assert diarizer_nemotron_npu._ensure_assets() is False
    assert diarizer_sortformer_npu._ensure_assets() is False
