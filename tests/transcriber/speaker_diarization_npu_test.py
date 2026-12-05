from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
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
from whisper_diarization.helpers import get_words_speaker_mapping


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


def test_speaker_id_asset_rows_are_pinned_for_both_chipsets():
    for table in (
        speaker_diarization_npu.SPEAKER_ID_NPU_ASSETS,
        diarizer_nemotron_npu.NEMOTRON_NPU_ASSETS,
        diarizer_sortformer_npu.SORTFORMER_V2_NPU_ASSETS,
    ):
        assert set(table) == set(speaker_diarization_npu.SUPPORTED_CHIPSETS)
        for row in table.values():
            assert row["file"].endswith(".zip")
            assert len(row["sha256"]) == 64
            assert row["zip_bytes"] > 0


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


def test_msdd_speaker_score_is_the_average_over_its_pairs():
    # One frame, three speakers. Speaker 1 wins both of its pairs mildly
    # (0.75, 0.5); speaker 2 loses one (0.25) and wins the other strongly
    # (0.95). NeMo averages over the pairs, which makes speaker 1 the winner;
    # taking the maximum would make it speaker 2.
    speaker_probs = np.zeros((1, 3), np.float32)
    scored = np.zeros(1, np.float32)
    seq, avg = np.zeros((50, 5, 192)), np.zeros((5, 192, 2))
    batch = [(0, 1, 0, 1, seq, avg), (0, 2, 0, 1, seq, avg),
             (1, 2, 0, 1, seq, avg)]
    preds = [np.array([[0.75, 0.25]]), np.array([[0.5, 0.5]]),
             np.array([[0.95, 0.05]])]

    speaker_diarization_npu._add_pair_scores(speaker_probs, scored, batch, preds)
    speaker_probs /= 2

    np.testing.assert_allclose(scored, [1.0])
    np.testing.assert_allclose(speaker_probs, [[0.625, 0.6, 0.275]], atol=1e-6)
    assert speaker_diarization_npu._turns_from_speaker_scores(
        speaker_probs, scored, np.ones(1)) == [(0, 250, 1)]


def test_msdd_each_speech_frame_goes_to_its_top_scoring_speaker():
    # 8 base frames of 0.25 s. Both speakers score above 0.5 everywhere, so
    # thresholding each speaker on its own would keep both active for the
    # whole two seconds; the top score alternates 2 / 1 / 2.
    speaker_probs = np.array(
        [[0.6, 0.9]] * 3 + [[0.9, 0.6]] * 2 + [[0.55, 0.9]] * 3, np.float32)

    assert speaker_diarization_npu._turns_from_speaker_scores(
        speaker_probs, np.ones(8), np.ones(8)) == [
        (0, 750, 2), (750, 1250, 1), (1250, 2000, 2)]


def test_msdd_turns_cover_only_scored_speech_frames():
    # 6 frames: 0-1 are silence, 3-4 were never scored by the decoder
    speaker_probs = np.tile(np.array([[0.9, 0.1]], np.float32), (6, 1))
    speech_frames = np.array([0, 0, 1, 1, 1, 1], np.float32)
    scored = np.array([1, 1, 1, 0, 0, 1], np.float32)

    assert speaker_diarization_npu._turns_from_speaker_scores(
        speaker_probs, scored, speech_frames) == [(500, 750, 1), (1250, 1500, 1)]


def test_msdd_single_speaker_owns_every_speech_frame():
    # With one speaker there are no pairs to score, so the scores stay empty.
    speaker_probs = np.zeros((4, 1), np.float32)

    assert speaker_diarization_npu._turns_from_speaker_scores(
        speaker_probs, np.zeros(4), np.ones(4)) == [(0, 1000, 1)]


def test_msdd_turns_label_the_transcript_with_every_speaker():
    # 20 s, both speakers above 0.5 throughout, the top score changing every
    # 4 s: upstream's word-to-speaker mapping has to show both speakers.
    speaker_probs = np.array(
        ([[0.6, 0.9]] * 16 + [[0.9, 0.6]] * 16) * 2 + [[0.55, 0.9]] * 16,
        np.float32)
    turns = speaker_diarization_npu._turns_from_speaker_scores(
        speaker_probs, np.ones(80), np.ones(80))
    # words sit 0.1 s past each half-second, clear of the turn boundaries
    words = [{"text": f"w{i}", "start": i * 0.5 + 0.1, "end": i * 0.5 + 0.45}
             for i in range(40)]

    mapping = get_words_speaker_mapping(words, turns, "start")

    assert [w["speaker"] for w in mapping] == (
        [2] * 8 + [1] * 8 + [2] * 8 + [1] * 8 + [2] * 8)
