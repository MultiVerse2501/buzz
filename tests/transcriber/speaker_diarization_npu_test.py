from pathlib import Path
from unittest.mock import MagicMock

import pytest

from buzz.cli import (
    CommandLineDiarizer,
    _add_transcription_tasks,
    resolve_speaker_diarizer,
)
from buzz.transcriber import (
    diarizer_nemotron_npu,
    diarizer_sortformer_npu,
    speaker_diarization_npu,
)
from buzz.widgets.transcriber.speaker_identification_options_widget import (
    DIARIZERS,
)


def test_diarizer_choices_include_all_npu_backends():
    expected = ("msdd", "nemotron", "sortformer")
    assert DIARIZERS == expected
    assert tuple(d.value for d in CommandLineDiarizer) == expected


@pytest.mark.parametrize(
    ("npu_disabled", "chipset", "expected"),
    [
        ("1", "x2-elite", "nemotron"),
        ("1", "x-elite", "nemotron"),
        ("1", "another-chipset", "msdd"),
        ("1", None, "msdd"),
        ("0", "x2-elite", "msdd"),
    ],
)
def test_default_diarizer_is_nemotron_only_where_the_npu_diarizers_run(
    monkeypatch, npu_disabled, chipset, expected
):
    monkeypatch.setenv("BUZZ_DIARIZER_NPU", npu_disabled)
    monkeypatch.setattr("buzz.npu_capability.detected_chipset", lambda: chipset)

    assert speaker_diarization_npu.npu_diarization_supported() is (expected == "nemotron")
    assert speaker_diarization_npu.default_diarizer() == expected


def test_cli_speaker_count_on_its_own_selects_msdd():
    assert resolve_speaker_diarizer("nemotron", False, 3) == "msdd"
    assert resolve_speaker_diarizer("nemotron", True, 3) == "nemotron"
    assert resolve_speaker_diarizer("nemotron", False, None) == "nemotron"


def test_cli_tasks_get_the_machine_default_diarizer(monkeypatch):
    monkeypatch.setenv("BUZZ_DIARIZER_NPU", "1")
    monkeypatch.setattr("buzz.npu_capability.detected_chipset", lambda: "x2-elite")
    app = MagicMock()

    _add_transcription_tasks(app, ["a.wav"], "model.bin", MagicMock(), set())

    task = app.add_task.call_args[0][0]
    assert task.speaker_diarizer == "nemotron"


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


def test_msdd_assets_exclude_the_compiled_decoder():
    assert set(speaker_diarization_npu.ASSET_FILES) == {
        "segmentation.bin", "segmentation.metadata.json", "titanet.onnx",
        "titanet.bin",
    }
    for row in speaker_diarization_npu.SPEAKER_ID_NPU_ASSETS.values():
        assert "-duo-" in row["file"]


def test_diarizer_assets_dir_names_each_backends_own_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("BUZZ_SPEAKER_ID_NPU_DIR", str(tmp_path / "msdd"))
    monkeypatch.setenv("BUZZ_NEMOTRON_NPU_DIR", str(tmp_path / "nemotron"))
    monkeypatch.setenv("BUZZ_SORTFORMER_V2_NPU_DIR", str(tmp_path / "sortformer"))

    assert speaker_diarization_npu.diarizer_assets_dir("msdd") == tmp_path / "msdd"
    assert speaker_diarization_npu.diarizer_assets_dir("nemotron") == tmp_path / "nemotron"
    assert speaker_diarization_npu.diarizer_assets_dir("sortformer") == tmp_path / "sortformer"
    assert speaker_diarization_npu.diarizer_assets_dir("unknown") is None


def test_ensure_msdd_checkpoint_fetches_the_ngc_original_once(monkeypatch, tmp_path):
    monkeypatch.setenv("BUZZ_SPEAKER_ID_NPU_DIR", str(tmp_path))
    calls = []

    def fake_download(url, path, sha256, size):
        calls.append((url, Path(path), sha256, size))
        Path(path).write_bytes(b"nemo")
        return True

    monkeypatch.setattr("buzz.model_loader.download_npu_asset_zip", fake_download)
    expected = tmp_path / "diar_msdd_telephonic.nemo"
    pin = speaker_diarization_npu.MSDD_CHECKPOINT

    assert speaker_diarization_npu.ensure_msdd_checkpoint() == expected
    assert speaker_diarization_npu.ensure_msdd_checkpoint() == expected
    assert calls == [(pin["url"], expected, pin["sha256"], pin["bytes"])]


def test_ensure_msdd_checkpoint_reports_a_failed_fetch(monkeypatch, tmp_path):
    monkeypatch.setenv("BUZZ_SPEAKER_ID_NPU_DIR", str(tmp_path))
    monkeypatch.setattr("buzz.model_loader.download_npu_asset_zip", lambda *args: False)

    assert speaker_diarization_npu.ensure_msdd_checkpoint() is None


def test_retired_decoder_files_are_removed_from_the_managed_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("BUZZ_SPEAKER_ID_NPU_DIR", raising=False)
    monkeypatch.setattr("buzz.model_loader.model_root_dir", str(tmp_path))
    assets = tmp_path / "speaker-id-npu"
    assets.mkdir()
    for name in ("msdd.onnx", "msdd.bin", "titanet.bin"):
        (assets / name).write_bytes(b"x")

    speaker_diarization_npu._remove_retired_decoder()

    assert [p.name for p in assets.iterdir()] == ["titanet.bin"]


def test_retired_decoder_files_stay_in_an_overridden_dir(monkeypatch, tmp_path):
    override = tmp_path / "custom"
    override.mkdir()
    (override / "msdd.bin").write_bytes(b"x")
    monkeypatch.setenv("BUZZ_SPEAKER_ID_NPU_DIR", str(override))

    speaker_diarization_npu._remove_retired_decoder()

    assert (override / "msdd.bin").is_file()
