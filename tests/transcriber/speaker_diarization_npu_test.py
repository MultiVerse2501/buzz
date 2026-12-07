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


def test_msdd_speech_regions_pad_and_clamp():
    # Two bursts get padded by default SPEECH_PAD_S (0.2 s) and clamped to [0, dur];
    # a sub-threshold burst (0.30 < SPEECH_THRESHOLD 0.4) and a tiny blip whose
    # padded span stays below min_region_s are dropped.
    fused = np.zeros((300, 3), np.float32)
    fused[2:20, 0] = 0.45
    fused[60:75, 0] = 0.30
    fused[150:165, 1] = 0.50
    fused[290:300, 2] = 0.45
    span = speaker_diarization_npu.FRAME_SPAN / speaker_diarization_npu.SR
    dur = 300 * span

    regions = speaker_diarization_npu._speech_regions(fused, dur)

    assert len(regions) == 3
    assert regions[0][0] == 0.0
    assert regions[0][1] == pytest.approx(20 * span + speaker_diarization_npu.SPEECH_PAD_S)
    assert regions[1][0] == pytest.approx(150 * span - speaker_diarization_npu.SPEECH_PAD_S)
    assert regions[1][1] == pytest.approx(165 * span + speaker_diarization_npu.SPEECH_PAD_S)
    # Tail burst must clamp to dur rather than overshooting by pad_s
    assert regions[2][1] == pytest.approx(dur)
    # Without padding, a single-frame burst (< MIN_REGION_S 0.2 s) is dropped
    assert speaker_diarization_npu._speech_regions(fused[59:63], 4 * span, pad_s=0.0) == []
    tiny = np.zeros((300, 3), np.float32)
    tiny[100:103, 0] = 0.50
    assert speaker_diarization_npu._speech_regions(tiny, dur, pad_s=0.0) == []


def test_msdd_silero_speech_regions_hysteresis_pad_and_clamp():
    # 0.032 s per chunk; 300 chunks = 9.6 s
    probs = [0.0] * 300
    # Sub-threshold blip (0.45 < SILERO_ENTER 0.5) is ignored
    for i in range(10, 20):
        probs[i] = 0.45
    # Speech starts at 0.5 -> holds through 0.38 (>= 0.35) -> ends at 0.2
    for i in range(50, 60):
        probs[i] = 0.60
    for i in range(60, 70):
        probs[i] = 0.38
    # Short gap (< 0.2 s = ~6 chunks) merges with next burst
    for i in range(73, 85):
        probs[i] = 0.65
    # Tail speech extending to the end clamps at dur
    for i in range(290, 300):
        probs[i] = 0.80
    dur = 9.6

    regions = speaker_diarization_npu._silero_speech_regions(probs, dur)

    assert len(regions) == 2
    assert regions[0][0] == pytest.approx(50 * 0.032 - speaker_diarization_npu.SPEECH_PAD_S)
    assert regions[0][1] == pytest.approx(85 * 0.032 + speaker_diarization_npu.SPEECH_PAD_S)
    assert regions[1][1] == pytest.approx(dur)


def test_msdd_subsegments_keep_tails_above_min_duration():
    # 1.15 s region at 0.5 s window / 0.25 s hop:
    # slices at 0.0 (0.5), 0.25 (0.5), 0.5 (0.5), 0.75 (0.40 > 0.05)
    subs = speaker_diarization_npu._subsegments(1.0, 1.15, 0.5, 0.25)
    assert len(subs) == 4
    assert pytest.approx(subs[0]) == (1.0, 0.5)
    assert pytest.approx(subs[-1]) == (1.75, 0.40)

    # 0.78 s region: final slice starting at 0.75 would have dur 0.03 <= 0.05, dropped
    subs_drop = speaker_diarization_npu._subsegments(0.0, 0.78, 0.5, 0.25)
    assert len(subs_drop) == 3

    # Region shorter than window yields one piece if > 0.05 s
    short = speaker_diarization_npu._subsegments(2.0, 0.3, 0.5, 0.25)
    assert len(short) == 1
    assert pytest.approx(short[0]) == (2.0, 0.3)
    assert speaker_diarization_npu._subsegments(2.0, 0.04, 0.5, 0.25) == []

    # Tail inside the loop <= MIN_SUBSEGMENT_S (0.05 s) is dropped when shift == window
    subs_tail = speaker_diarization_npu._subsegments(0.0, 0.54, 0.5, 0.5)
    assert len(subs_tail) == 1
    assert pytest.approx(subs_tail[0]) == (0.0, 0.5)


def test_msdd_align_multiscale_sequence_picks_nearest_center():
    coarse_subs = [(0.0, 1.0), (1.0, 1.0)]  # centers 0.5, 1.5
    # center 1.0 is an exact tie between 0.5 and 1.5 -> must pick left (index 0)
    base_subs = [(0.0, 0.5), (0.75, 0.5), (1.25, 0.5)]  # centers 0.25, 1.0, 1.5
    coarse_emb = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    base_emb = np.eye(3, 2, dtype=np.float32)

    seq = speaker_diarization_npu._align_multiscale_sequence(
        [(coarse_subs, coarse_emb), (base_subs, base_emb)]
    )

    assert seq.shape == (3, 2, 2)
    np.testing.assert_allclose(seq[:, 0], [[1, 0], [1, 0], [0, 1]])
    np.testing.assert_allclose(seq[:, 1], base_emb)


def test_msdd_cluster_multiscale_separates_speakers_and_handles_short_clips():
    rng = np.random.default_rng(0)
    proto_a = np.zeros(192, np.float32)
    proto_b = np.zeros(192, np.float32)
    proto_a[0] = 10.0
    proto_b[1] = 10.0
    base_subs = (
        [(i * 0.25, 0.5) for i in range(45)]
        + [(20.0 + i * 0.25, 0.5) for i in range(45)]
    )
    coarse_subs = (
        [(i * 0.75, 1.5) for i in range(15)]
        + [(20.0 + i * 0.75, 1.5) for i in range(15)]
    )
    base_emb = np.stack(
        [proto_a + rng.normal(0, 0.05, 192).astype(np.float32) for _ in range(45)]
        + [proto_b + rng.normal(0, 0.05, 192).astype(np.float32) for _ in range(45)]
    )
    coarse_emb = np.stack(
        [proto_a] * 15 + [proto_b] * 15
    ).astype(np.float32)

    labels_auto, k_auto = speaker_diarization_npu._cluster_multiscale(
        [(coarse_subs, coarse_emb), (base_subs, base_emb)]
    )
    assert k_auto == 2
    assert len(set(labels_auto[:45])) == 1
    assert len(set(labels_auto[45:])) == 1
    assert labels_auto[0] != labels_auto[45]

    labels_exact, k_exact = speaker_diarization_npu._cluster_multiscale(
        [(coarse_subs, coarse_emb), (base_subs, base_emb)], num_speakers=2,
    )
    assert k_exact == 2
    assert set(labels_exact[:45]) != set(labels_exact[45:])

    # Explicit num_speakers != auto k must be honoured
    _, k_forced = speaker_diarization_npu._cluster_multiscale(
        [(coarse_subs, coarse_emb), (base_subs, base_emb)], num_speakers=3,
    )
    assert k_forced == 3

    # Single subsegment: clamps oracle_num_speakers without crashing
    one_sub = [(0.0, 0.3)]
    one_emb = proto_a[None, :]
    labels_one, k_one = speaker_diarization_npu._cluster_multiscale(
        [(one_sub, one_emb)], num_speakers=4,
    )
    assert k_one == 1
    assert labels_one.tolist() == [0]


def test_msdd_cluster_multiscale_three_speakers_and_longform_chunking(monkeypatch):
    rng = np.random.default_rng(1)
    protos = []
    for idx in range(3):
        p = np.zeros(192, np.float32)
        p[idx] = 10.0
        protos.append(p)
    base_subs = [
        (spk * 30.0 + i * 0.25, 0.5) for spk in range(3) for i in range(30)
    ]
    coarse_subs = [
        (spk * 30.0 + i * 0.75, 1.5) for spk in range(3) for i in range(10)
    ]
    base_emb = np.stack(
        [protos[spk] + rng.normal(0, 0.05, 192).astype(np.float32)
         for spk in range(3) for _ in range(30)]
    )
    coarse_emb = np.stack(
        [protos[spk] for spk in range(3) for _ in range(10)]
    ).astype(np.float32)

    assert speaker_diarization_npu.MAX_RP_THRESHOLD == 0.25
    assert speaker_diarization_npu.MAX_SPEAKERS == 8

    labels_auto, k_auto = speaker_diarization_npu._cluster_multiscale(
        [(coarse_subs, coarse_emb), (base_subs, base_emb)]
    )
    assert k_auto == 3
    assert len({int(labels_auto[0]), int(labels_auto[30]), int(labels_auto[60])}) == 3

    # Force LongFormSpeakerClustering chunked path (90 > 40)
    monkeypatch.setattr(speaker_diarization_npu, "EMBEDDINGS_PER_CHUNK", 40)
    monkeypatch.setattr(speaker_diarization_npu, "CHUNK_CLUSTER_COUNT", 12)
    labels_long, k_long = speaker_diarization_npu._cluster_multiscale(
        [(coarse_subs, coarse_emb), (base_subs, base_emb)]
    )
    assert k_long == 3
    for spk in range(3):
        assert len(set(labels_long[spk * 30:(spk + 1) * 30])) == 1
    assert len({int(labels_long[0]), int(labels_long[30]), int(labels_long[60])}) == 3


def test_msdd_speaker_score_is_the_average_over_its_pairs():
    # One subsegment, three speakers. Speaker 1 wins both of its pairs mildly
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
    assert speaker_diarization_npu._turns_from_subsegments(
        [(0.0, 0.5)], speaker_probs) == [(0, 500, 1)]


def test_msdd_turns_split_midpoints_and_merge_same_speaker():
    # Four overlapping 0.5 s steps (hop 0.25 s) inside one speech region plus a
    # separate later step after a gap. Both speakers score above 0.5 throughout;
    # winner alternates 2 / 2 / 1 / 2 | 1.
    # Step 0 [0.00, 0.50] spk 2 + Step 1 [0.25, 0.75] spk 2 -> [0.00, 0.375] + [0.375, 0.625] -> merged [0.00, 0.625]
    # Step 2 [0.50, 1.00] spk 1 -> midpoint with step 1 at 0.625, midpoint with step 3 [0.75, 1.25] at 0.875
    base_subs = [(0.0, 0.5), (0.25, 0.5), (0.5, 0.5), (0.75, 0.5), (2.0, 0.5)]
    speaker_probs = np.array([
        [0.6, 0.9],
        [0.6, 0.9],
        [0.9, 0.6],
        [0.55, 0.9],
        [0.9, 0.6],
    ], np.float32)

    assert speaker_diarization_npu._turns_from_subsegments(
        base_subs, speaker_probs) == [
        (0, 625, 2), (625, 875, 1), (875, 1250, 2), (2000, 2500, 1)]


def test_msdd_single_speaker_owns_every_subsegment():
    base_subs = [(0.0, 0.5), (0.25, 0.5), (0.5, 0.5)]
    speaker_probs = np.zeros((3, 1), np.float32)

    assert speaker_diarization_npu._turns_from_subsegments(
        base_subs, speaker_probs) == [(0, 1000, 1)]


def test_msdd_turns_label_the_transcript_with_every_speaker():
    # 20 s of overlapping 0.5 s steps, both speakers above 0.5 throughout, top
    # score changing every 4 s: upstream's word-to-speaker mapping shows both.
    base_subs = [(i * 0.25, 0.5) for i in range(79)]
    speaker_probs = np.array(
        ([[0.6, 0.9]] * 16 + [[0.9, 0.6]] * 16) * 2 + [[0.55, 0.9]] * 15,
        np.float32)
    turns = speaker_diarization_npu._turns_from_subsegments(base_subs, speaker_probs)
    # words sit 0.2 s past each half-second, clear of the 0.125 s midpoint shifts
    words = [{"text": f"w{i}", "start": i * 0.5 + 0.2, "end": i * 0.5 + 0.45}
             for i in range(40)]

    mapping = get_words_speaker_mapping(words, turns, "start")

    assert [w["speaker"] for w in mapping] == (
        [2] * 8 + [1] * 8 + [2] * 8 + [1] * 8 + [2] * 8)


def test_msdd_split_infer_uses_per_window_cluster_references(monkeypatch):
    # 70 base steps (> SEQ_T=50): window 0 (steps 0..49) has only speaker 0,
    # window 1 (steps 50..69) has only speaker 1. Per-window references must
    # zero out the absent speaker in each window (NeMo get_range_average).
    n_steps = 70
    proto_0 = np.full((5, 192), 1.0, np.float32)
    proto_1 = np.full((5, 192), -2.0, np.float32)
    base_subs = [(i * 0.25, 0.5) for i in range(n_steps)]
    seq = np.empty((n_steps, 5, 192), np.float32)
    seq[:50] = proto_0
    seq[50:] = proto_1
    labels = np.array([0] * 50 + [1] * 20, dtype=int)

    monkeypatch.setattr(speaker_diarization_npu, "_speech_regions",
                        lambda *a, **kw: [(0.0, 18.0)])
    monkeypatch.setattr(speaker_diarization_npu, "_subsegments",
                        lambda *a, **kw: base_subs)
    monkeypatch.setattr(speaker_diarization_npu, "_cluster_multiscale",
                        lambda *a, **kw: (labels, 2))
    monkeypatch.setattr(speaker_diarization_npu, "_align_multiscale_sequence",
                        lambda *a, **kw: seq)

    seen_avgs = []

    class FakeSeg:
        def run(self, _outs, feeds):
            n = feeds["waveforms"].shape[0]
            return [np.zeros((n, speaker_diarization_npu.OUT_FRAMES, 7), np.float32)]

    class FakeTitanet:
        def run(self, _outs, feeds):
            n = feeds["audio_signal"].shape[0]
            return [np.zeros((n, 192), np.float32)]

    class FakeDecoder:
        def predict(self, win_seqs, avgs):
            seen_avgs.append(avgs.copy())
            out = np.empty((len(win_seqs), speaker_diarization_npu.SEQ_T, 2), np.float32)
            for i, a in enumerate(avgs):
                # speaker 0 active when column 0 is non-zero; speaker 1 when col 1 is non-zero
                s0 = 0.9 if np.any(a[:, :, 0] != 0) else 0.1
                s1 = 0.9 if np.any(a[:, :, 1] != 0) else 0.1
                out[i, :, 0] = s0
                out[i, :, 1] = s1
            return out

    audio = np.zeros(int(18.0 * speaker_diarization_npu.SR), np.float32)
    turns = speaker_diarization_npu._diarize_impl(
        audio,
        {"segmentation": FakeSeg(), "titanet": FakeTitanet(), "decoder": FakeDecoder()},
    )

    assert len(seen_avgs) == 1
    assert seen_avgs[0].shape == (2, 5, 192, 2)
    # Window 0: speaker 0 present, speaker 1 absent (zeros)
    np.testing.assert_allclose(seen_avgs[0][0, :, :, 0], proto_0)
    np.testing.assert_allclose(seen_avgs[0][0, :, :, 1], 0.0)
    # Window 1: speaker 0 absent (zeros), speaker 1 present
    np.testing.assert_allclose(seen_avgs[0][1, :, :, 0], 0.0)
    np.testing.assert_allclose(seen_avgs[0][1, :, :, 1], proto_1)
    assert [spk for _, _, spk in turns] == [1, 2]


def test_msdd_diarize_uses_silero_vad_and_half_window_hop(monkeypatch):
    # Single 3.0 s speech region across 5 scales (1.5, 1.25, 1.0, 0.75, 0.5)
    # with hop = s / 2.0 produces 3 + 4 + 5 + 7 + 11 = 30 subsegments
    # (hop = s would only produce 18). Also verifies Silero VAD resets state
    # and replaces pyannote segmentation when present in sessions.
    class FakeVad:
        def __init__(self):
            self._state = np.ones((1, 2, 128), np.float32)
            self._context = np.ones((1, 64), np.float32)
            self.saw_zeroed_state = False

        def speech_probs(self, audio):
            self.saw_zeroed_state = (
                not np.any(self._state) and not np.any(self._context)
            )
            # 150 chunks = 4.8 s; speech active in chunks 25..107 (~2.62 s),
            # padded +/- 0.2 s -> ~3.0 s region
            probs = [0.0] * 150
            for i in range(25, 108):
                probs[i] = 0.9
            return probs

    seen_embeds = []

    class FakeTitanet:
        def run(self, _outs, feeds):
            n = feeds["audio_signal"].shape[0]
            seen_embeds.append(feeds["audio_signal"].copy())
            return [np.ones((n, 192), np.float32)]

    class FakeSegShouldNotRun:
        def run(self, *_a, **_kw):
            raise AssertionError("pyannote segmentation should not run when Silero VAD is active")

    class FakeDecoder:
        def predict(self, win_seqs, _avgs):
            return np.full((len(win_seqs), speaker_diarization_npu.SEQ_T, 2), 0.5, np.float32)

    seen_counts = []

    def fake_cluster(per_scale, num_speakers=None):
        seen_counts.extend(len(subs) for subs, _ in per_scale)
        return np.zeros(len(per_scale[-1][0]), int), 1

    monkeypatch.setattr(speaker_diarization_npu, "_cluster_multiscale", fake_cluster)

    vad = FakeVad()
    audio = np.sin(np.linspace(0, 200, int(4.8 * speaker_diarization_npu.SR), dtype=np.float32))
    turns = speaker_diarization_npu._diarize_impl(
        audio,
        {
            "vad": vad,
            "segmentation": FakeSegShouldNotRun(),
            "titanet": FakeTitanet(),
            "decoder": FakeDecoder(),
        },
    )

    assert vad.saw_zeroed_state
    # 3.056 s region with hop = s / 2.0 produces [4, 4, 6, 8, 12] = 34 pieces
    # (hop = s would produce [3, 3, 4, 5, 7] = 22 pieces)
    assert seen_counts == [4, 4, 6, 8, 12]
    assert sum(seen_counts) > speaker_diarization_npu.TITANET_BATCH
    assert len(turns) == 1


def test_titanet_features_matches_nemo_filterbank_shape_and_norm():
    rng = np.random.default_rng(7)
    wav = rng.standard_normal(speaker_diarization_npu.SR).astype(np.float32) * 0.1
    feats, seq_len = speaker_diarization_npu._titanet_features(wav)

    assert feats.shape == (speaker_diarization_npu.N_MELS, speaker_diarization_npu.FEAT_T)
    assert feats.dtype == np.float32
    assert seq_len == 100
    # Valid frames are zero-mean per mel bin; padded frames are zero
    np.testing.assert_allclose(feats[:, :seq_len].mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_array_equal(feats[:, seq_len:], 0.0)
