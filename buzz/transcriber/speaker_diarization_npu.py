"""Speaker diarization on the Snapdragon NPU for the MSDD algorithm — the
ARM64 backend for the speaker identification worker's diarization stage.

MSDD runs as a hybrid through the app's pinned ORT-QNN runtime
(onnxruntime-qnn wheel, QAIRT 2.50.40) plus one CPU model:

  1. pyannote segmentation (Qualcomm AI Hub prebuilt, release v0.66.0)
     — speech/slot activity, waveform-in [32,1,80000] -> [32,293,7]
  2. titanet_large speaker embedding (compiled from the same weights the
     NeMo MSDD path uses) — [32,80,150] mel + length -> [32,192]
  3. MSDD decoder on the CPU, from NVIDIA's unmodified diar_msdd_telephonic
     checkpoint (buzz.transcriber.msdd_decoder) — [B,50,5,192] +
     [B,5,192,2] -> per-frame 2-speaker probabilities

The decoder is not distributed with the app. Its checkpoint carries no
license to redistribute a compiled derivative, so the user's machine fetches
NVIDIA's own archive from NGC on first use, the way upstream Buzz's NeMo path
does.

Orchestration (NeMo's inference recipe, using nemo_clustering.SpeakerClustering):
pyannote speech activity → multiscale titanet embeddings (5 scales, batch-32) →
multi-scale NME-SC spectral clustering → base-scale steps with nearest-centre
scale mapping → 50-step split-window MSDD per speaker pair (per-window cluster
references) → scores averaged over each speaker's pairs → top-scoring speaker
per step → contiguous merged turns.

Assets (the two compiled contexts + the prebuilt segmentation context) live in
`<model_root>/speaker-id-npu/` (or `BUZZ_SPEAKER_ID_NPU_DIR`):

  segmentation.bin                  pyannote context (raw QNN blob)
  segmentation.metadata.json        its I/O contract (wrapper building)
  titanet.onnx / titanet.bin        EPContext pair (batch-32)
  diar_msdd_telephonic.nemo         NVIDIA's checkpoint, fetched from NGC on
                                    first MSDD use (not part of the bundle)

Download-at-first-use rides the P3 GitHub-Releases hosting decision; until
then the directory is provisioned out-of-band. All NPU sessions are opened
lazily on first use and cached for the process lifetime. Set
BUZZ_DIARIZER_NPU=0 to force the legacy (NeMo) diarizer path.

The identification worker's aligner acoustic pass (its steps 3-5) reuses the
transcription engine's compiled MMS-300m whole-graph — the asset behind
BUZZ_MMS_ALIGNER_DIR or `<model_root>/mms-aligner-npu/<chipset>/` — via
create_emissions_provider(), so one asset serves the engine's word-timestamp
arm and the speaker-identification emissions alike. Without it the worker
falls back to the CPU torch aligner unchanged.
"""

import functools
import json
import logging
import math
import os
from pathlib import Path

import numpy as np

SR = 16000
SEG_FRAMES = 80000          # 5 s window (samples)
SEG_STEP_S = 1.0            # window step (s)
SEG_BATCH = 32
OUT_FRAMES = 293
FRAME_SPAN = SEG_FRAMES / OUT_FRAMES      # ~17.06 ms per output frame
MAX_SLOTS = 3
POWERSET_TABLE = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
FEAT_T = 150                # titanet mel frames (1.5 s pad-to-longest)
TITANET_BATCH = 32
N_MELS = 80
SEQ_T = 50                  # MSDD split-infer window (base subsegment steps)
DECODER_BATCH = 64          # decoder windows per CPU forward pass
SCALES = (1.5, 1.25, 1.0, 0.75, 0.5)
SPEECH_THRESHOLD = 0.2
SPEECH_PAD_S = 0.2
MIN_REGION_S = 0.2
MIN_SUBSEGMENT_S = 0.05
MAX_RP_THRESHOLD = 0.25
ENHANCED_COUNT_THRES = 80
SPARSE_SEARCH_VOLUME = 30
MAX_SPEAKERS = 8
ASSET_SUBDIR = "speaker-id-npu"
# Chipsets with compiled contexts for the NPU diarizers: x2-elite (HTP v81)
# and x-elite (HTP v73).
SUPPORTED_CHIPSETS = ("x2-elite", "x-elite")

# The two compiled contexts this app distributes for MSDD. The decoder is not
# among them: it runs on the CPU from NVIDIA's checkpoint (MSDD_CHECKPOINT).
ASSET_FILES = ("segmentation.bin", "segmentation.metadata.json",
               "titanet.onnx", "titanet.bin")
# Files earlier releases provisioned into the asset directory for the compiled
# decoder; no longer used.
RETIRED_DECODER_FILES = ("msdd.onnx", "msdd.bin")

# NVIDIA's unmodified diar_msdd_telephonic checkpoint, fetched from NGC on
# first MSDD use. The .nemo is a gzipped tar (model_config.yaml +
# model_weights.ckpt); only the msdd.* weights are read.
MSDD_CHECKPOINT = {
    "url": ("https://api.ngc.nvidia.com/v2/models/nvidia/nemo/"
            "diar_msdd_telephonic/versions/1.0.1/files/diar_msdd_telephonic.nemo"),
    "file": "diar_msdd_telephonic.nemo",
    "sha256": "450f6bd279a3f78348f6e883359f9b3b34687dbd15814fd0f10e446ca0f708f6",
    "bytes": 107609008,
}

# Registry rows for the bundle, one per chipset — native context per
# zip (x2-elite = our v81 titanet compile j5788x7vp plus the Qualcomm v81
# prebuilt segmentation; x-elite = the 2026-11-23 v73 cloud compile plus the
# v73 prebuilt segmentation). The app's speaker-id-npu/ dir stays single: the
# chipset only picks WHICH zip downloads or gets copied in. Same {file,
# sha256, zip_bytes} pinning as WHISPER_NPU_ASSETS, served from the fork's
# npu-assets release. This chipset-specific packaging is temporary — the
# long-term aim is hosting these blobs on Hugging Face.
SPEAKER_ID_NPU_ASSETS = {
    "x2-elite": {
        "file": "speaker-id-npu-duo-x2-elite-qairt250.zip",
        "sha256": "c5f5e893a1aefdbafe41d9ba661a332e1f0b09006e9b427d8cbaa3b2e386435e",
        "zip_bytes": 101202903,
    },
    "x-elite": {
        "file": "speaker-id-npu-duo-x-elite-qairt250.zip",
        "sha256": "2d248f2c53ba5711e59bbb66dd033918af9c1390fbba331f7c640e6d93550467",
        "zip_bytes": 94047186,
    },
}

_ASSETS_CHECKED = False
_SESSIONS = None            # {name: InferenceSession} (cached)
_DECODER = None             # the CPU MSDD decoder (cached)


# --- assets ---------------------------------------------------------------------

def _model_root() -> Path:
    from buzz.model_loader import model_root_dir
    return Path(model_root_dir)


def assets_dir() -> Path:
    """Resolved asset directory (env override wins)."""
    override = os.getenv("BUZZ_SPEAKER_ID_NPU_DIR")
    if override:
        return Path(override)
    return _model_root() / ASSET_SUBDIR


def npu_diarization_supported() -> bool:
    """Whether the NPU diarizers can run on this machine: not disabled by
    BUZZ_DIARIZER_NPU and a chipset with compiled contexts."""
    if os.getenv("BUZZ_DIARIZER_NPU", "1") == "0":
        return False
    try:
        from buzz.npu_capability import detected_chipset
        return detected_chipset() in SUPPORTED_CHIPSETS
    except Exception:
        return False


def default_diarizer() -> str:
    """Nemotron-3 where the NPU diarizers run (Snapdragon machines), upstream's
    MSDD everywhere else."""
    return "nemotron" if npu_diarization_supported() else "msdd"


def is_available() -> bool:
    """Both compiled contexts and the prebuilt segmentation are present, on a
    supported chipset, and not disabled by env."""
    if not npu_diarization_supported():
        return False
    d = assets_dir()
    return all((d / f).is_file() for f in ASSET_FILES)


def _ensure_assets() -> bool:
    """Download-on-first-use for the MSDD bundle (no-op when the files are
    present). Only attempts on a supported chipset with the NPU diarizer
    enabled, downloading the detected chipset's zip row; failures return False
    and callers treat the NPU path as unavailable."""
    if os.getenv("BUZZ_DIARIZER_NPU", "1") == "0":
        return False
    try:
        from buzz.npu_capability import detected_chipset
        chipset = detected_chipset()
        if chipset not in SPEAKER_ID_NPU_ASSETS:
            return False
    except Exception:
        return False
    if all((assets_dir() / f).is_file() for f in ASSET_FILES):
        return True
    asset = SPEAKER_ID_NPU_ASSETS[chipset]
    try:
        from buzz.model_loader import (download_npu_asset_zip,
                                       extract_npu_asset_zip, npu_asset_url)

        d = assets_dir()
        os.makedirs(d.parent, exist_ok=True)
        zip_path = str(d.parent / asset["file"])
        if not os.path.isfile(zip_path):
            if not download_npu_asset_zip(
                    npu_asset_url(asset["file"]), zip_path,
                    asset["sha256"], asset["zip_bytes"]):
                return False
        if not extract_npu_asset_zip(zip_path, str(d)):
            return False
    except Exception:
        logging.warning("Speaker-ID NPU asset provisioning failed",
                        exc_info=True)
        return False
    return is_available()


def ensure_msdd_checkpoint() -> Path | None:
    """The path of NVIDIA's diar_msdd_telephonic checkpoint inside the asset
    directory, fetched from NGC on first use. None when the download failed
    or the file does not match its pin."""
    path = assets_dir() / MSDD_CHECKPOINT["file"]
    if path.is_file():
        return path

    from buzz.model_loader import download_npu_asset_zip

    logging.info("Fetching NVIDIA diar_msdd_telephonic from NGC "
                 "(%.0f MB)", MSDD_CHECKPOINT["bytes"] / 1e6)
    if not download_npu_asset_zip(MSDD_CHECKPOINT["url"], str(path),
                                  MSDD_CHECKPOINT["sha256"],
                                  MSDD_CHECKPOINT["bytes"]):
        return None
    return path


def _decoder():
    """The CPU MSDD decoder, loaded once per process."""
    global _DECODER
    if _DECODER is None:
        from buzz.transcriber.msdd_decoder import MsddDecoder

        checkpoint = ensure_msdd_checkpoint()
        if checkpoint is None:
            raise RuntimeError(
                "MSDD needs NVIDIA's diar_msdd_telephonic checkpoint, which "
                f"could not be fetched from NGC into {assets_dir()}. Check "
                "the network connection and try again.")
        _DECODER = MsddDecoder.load(checkpoint)
    return _DECODER


def _remove_retired_decoder() -> None:
    """Drop the compiled decoder files that earlier releases provisioned into
    the app-managed asset directory; the decoder runs on the CPU now. An
    env-overridden directory is never touched."""
    if os.getenv("BUZZ_SPEAKER_ID_NPU_DIR"):
        return
    for name in RETIRED_DECODER_FILES:
        try:
            (assets_dir() / name).unlink()
        except OSError:
            pass


def _sessions() -> dict:
    """Open the two QNN sessions lazily (cached for the process)."""
    global _SESSIONS, _ASSETS_CHECKED
    if _SESSIONS is not None:
        return _SESSIONS
    import onnxruntime as ort

    from buzz.npu_capability import get_qnn_ep_devices

    devices = get_qnn_ep_devices()
    if not devices:
        raise RuntimeError(
            "NPU speaker diarization: no QNN devices available.")
    d = assets_dir()
    _ensure_assets()
    if not is_available():
        raise RuntimeError(
            "NPU speaker diarization assets are missing from "
            f"{d} (expected segmentation.bin, titanet.onnx/.bin).")

    def sess(path: Path) -> "ort.InferenceSession":
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.add_provider_for_devices(devices, {})
        return ort.InferenceSession(str(path), sess_options=opts)

    _SESSIONS = {
        "segmentation": sess(_segmentation_wrapper(d)),
        "titanet": sess(d / "titanet.onnx"),
    }
    _ASSETS_CHECKED = True
    return _SESSIONS


def _segmentation_wrapper(d: Path) -> Path:
    """The pyannote context ships as a raw QNN blob; build (once) the thin
    EPContext wrapper ONNX that ORT-QNN loads, from the metadata contract."""
    wrapper = d / "segmentation_wrapper.onnx"
    if wrapper.is_file():
        return wrapper
    import onnx
    from onnx import TensorProto, helper

    meta = json.loads((d / "segmentation.metadata.json").read_text(encoding="utf-8"))
    spec = meta["model_files"]["segmentation.bin"]
    et_map = {"float32": TensorProto.FLOAT, "float16": TensorProto.FLOAT16,
              "int32": TensorProto.INT32}

    def vi(name, entry):
        return helper.make_tensor_value_info(
            name, et_map[entry["dtype"]], entry["shape"])

    node = helper.make_node(
        "EPContext", list(spec["inputs"]), list(spec["outputs"]), "QNNContext",
        domain="com.microsoft",
        ep_cache_context="segmentation.bin", embed_mode=0, source="QNN",
    )
    m = helper.make_model(
        helper.make_graph([node], "diarization",
                          [vi(n, spec["inputs"][n]) for n in spec["inputs"]],
                          [vi(n, spec["outputs"][n]) for n in spec["outputs"]]),
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="Qualcomm AI Hub Workbench",
    )
    m.ir_version = 13
    onnx.save(m, str(wrapper))
    logging.debug("Speaker diarization NPU: built segmentation wrapper %s", wrapper)
    return wrapper


# --- frontends --------------------------------------------------------------------

def hz2mel(f):
    return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)


@functools.lru_cache(maxsize=8)
def _mel_banks_kaldi(n_mels: int, n_fft: int, sr: int,
                     low_f: float, high_f: float) -> np.ndarray:
    """Kaldi MelBanks (vtln off) — verbatim port of the harness bank
    (diarization_common._mel_banks_kaldi) the titanet features were validated
    with."""
    if high_f <= 0.0:
        high_f = sr / 2.0 - low_f if low_f > 0 else sr / 2.0
    mel_low, mel_high = hz2mel(np.array([low_f, high_f]))
    mels = np.linspace(mel_low, mel_high, n_mels + 2)
    freqs = 700.0 * (np.exp(mels / 1127.0) - 1.0)
    bins = np.floor((n_fft + 1) * freqs / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for b in range(n_mels):
        l, c, r = bins[b], bins[b + 1], bins[b + 2]
        up = (freqs[b + 1] - freqs[b]) / max(c - l, 1)
        dn = (freqs[b + 1] - freqs[b]) / max(r - c, 1)
        if c > l:
            fb[b, l:c] = up * (np.arange(l, c) - l)
        if r > c:
            fb[b, c:r] = dn * (r - np.arange(c, r))
        fb[b, c] = 1.0
    return fb


def _kaldi_fbank(wave1d: np.ndarray, n_mels: int = N_MELS) -> np.ndarray:
    """Kaldi-style 80-mel log-fbank (25/10 ms, povey, snip_edges, low_freq 20)
    in numpy — verbatim port of the harness dc.kaldi_fbank the titanet features
    were validated with (the torchaudio.compliance.kaldi.fbank call the weights
    were exported for)."""
    x = np.asarray(wave1d, dtype=np.float64)
    flen, fshift, nfft = 400, 160, 512
    n = 1 + max(0, (len(x) - flen) // fshift)
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n, flen), strides=(x.strides[0] * fshift, x.strides[0])).copy()
    frames -= frames.mean(axis=1, keepdims=True)
    pre = np.empty_like(frames)
    pre[:, 0] = frames[:, 0] * (1.0 - 0.97)
    pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    i = np.arange(flen, dtype=np.float64)
    win = (0.54 - 0.46 * np.cos(2 * np.pi * i / (flen - 1))) ** 0.85
    frames = pre * win[None, :]
    spec = np.abs(np.fft.rfft(frames, n=nfft, axis=1)) ** 2 / nfft
    fb = _mel_banks_kaldi(n_mels, nfft, SR, 20.0, 0.0)
    # einsum avoids waking OpenBLAS worker threads for this tiny (<=148 x 257) x (257 x 80) product
    return np.log(np.maximum(np.einsum("ij,kj->ik", spec, fb), 1e-10)).astype(np.float32)


def _titanet_features(wav1d: np.ndarray) -> tuple[np.ndarray, int]:
    """(80,150) features + valid-frame count (nemo_norm + pad-to-longest)."""
    fb = _kaldi_fbank(wav1d)
    n_valid = fb.shape[0]
    fb = (fb - fb.mean(axis=0, keepdims=True)) / (fb.std(axis=0, keepdims=True) + 1e-5)
    if fb.shape[0] < FEAT_T:
        fb = np.concatenate([fb, np.repeat(fb[-1:], FEAT_T - fb.shape[0], axis=0)], axis=0)
    fb = fb[:FEAT_T]                      # defensive crop (windows ≤ 1.5 s)
    return fb.T.astype(np.float32), min(n_valid, FEAT_T)


# --- windows / powerset / fusion ---------------------------------------------------

def _sliding_chunks(audio: np.ndarray) -> list[np.ndarray]:
    out, start = [], 0
    while start + SEG_FRAMES <= len(audio):
        out.append(audio[start:start + SEG_FRAMES])
        start += int(SEG_STEP_S * SR)
    if start < len(audio):
        tail = audio[start:]
        out.append(np.concatenate([tail, np.zeros(SEG_FRAMES - len(tail), np.float32)]))
    return out


def _powerset_to_slots(probs: np.ndarray) -> np.ndarray:
    out = np.zeros(probs.shape[:-1] + (MAX_SLOTS,), dtype=np.float32)
    for j, subset in enumerate(POWERSET_TABLE):
        for slot in subset:
            out[..., slot] = np.maximum(out[..., slot], probs[..., j])
    return out


def _window_frame_offset(w: int) -> int:
    return int(round(w * SEG_STEP_S * SR / FRAME_SPAN))


def _fuse_windows(win_slots: np.ndarray, n_windows: int) -> np.ndarray:
    total = _window_frame_offset(n_windows - 1) + OUT_FRAMES + 1
    acc = np.zeros((total, MAX_SLOTS), np.float64)
    cnt = np.zeros((total, 1), np.float64)
    for w, p in enumerate(win_slots):
        i0 = _window_frame_offset(w)
        acc[i0:i0 + OUT_FRAMES] += p
        cnt[i0:i0 + OUT_FRAMES] += 1.0
    return (acc / np.maximum(cnt, 1.0)).astype(np.float32)


def _speech_regions(fused: np.ndarray, dur: float,
                    threshold: float = SPEECH_THRESHOLD,
                    pad_s: float = SPEECH_PAD_S,
                    min_region_s: float = MIN_REGION_S) -> list[tuple[float, float]]:
    """Fused per-slot probabilities → padded [(start_s, end_s)] speech regions
    clamped to [0, dur]."""
    span = FRAME_SPAN / SR
    speech = fused.max(axis=1) > threshold
    regions: list[tuple[float, float]] = []
    i, n = 0, len(speech)
    while i < n:
        if not speech[i]:
            i += 1
            continue
        j = i
        while j < n and speech[j]:
            j += 1
        a = max(0.0, i * span - pad_s)
        b = min(dur, j * span + pad_s)
        if b - a >= min_region_s:
            regions.append((a, b))
        i = j
    return regions


def _subsegments(offset: float, duration: float, window: float,
                 shift: float) -> list[tuple[float, float]]:
    """Cut (start_s, dur_s) pieces inside a speech region, matching NeMo's
    get_subsegments_scriptable while keeping pieces longer than MIN_SUBSEGMENT_S."""
    if duration <= MIN_SUBSEGMENT_S:
        return []
    base = math.ceil((duration - window) / shift)
    slices = 1 if base < 0 else base + 1
    out: list[tuple[float, float]] = []
    region_end = offset + duration
    for i in range(slices):
        st = offset + i * shift
        en = min(st + window, region_end)
        if en - st > MIN_SUBSEGMENT_S:
            out.append((st, en - st))
    return out


def _align_multiscale_sequence(
    per_scale: list[tuple[list[tuple[float, float]], np.ndarray]],
) -> np.ndarray:
    """Map each scale's embeddings onto the base-scale subsegment steps by
    nearest segment midpoint (NeMo get_argmin_mat)."""
    base_subs, base_emb = per_scale[-1]
    t_steps = len(base_subs)
    seq = np.empty((t_steps, len(per_scale), base_emb.shape[1]), dtype=np.float32)
    if t_steps == 0:
        return seq
    centers = np.array([st + du / 2.0 for st, du in base_subs], dtype=np.float64)
    for si, (subs, emb) in enumerate(per_scale):
        if si == len(per_scale) - 1 and len(subs) == t_steps:
            seq[:, si] = emb
            continue
        sc = np.array([st + du / 2.0 for st, du in subs], dtype=np.float64)
        pos = np.searchsorted(sc, centers)
        left = np.clip(pos - 1, 0, len(sc) - 1)
        right = np.clip(pos, 0, len(sc) - 1)
        pick_right = np.abs(sc[right] - centers) < np.abs(sc[left] - centers)
        seq[:, si] = emb[np.where(pick_right, right, left)]
    return seq


def _cluster_multiscale(
    per_scale: list[tuple[list[tuple[float, float]], np.ndarray]],
    num_speakers: int | None = None,
) -> tuple[np.ndarray, int]:
    """Run NeMo's multi-scale NME-SC spectral clustering on CPU torch and return
    (dense_0based_labels_for_base_scale, k)."""
    import torch

    from buzz.transcriber.nemo_clustering import SpeakerClustering

    n_base = len(per_scale[-1][0])
    embs = torch.from_numpy(
        np.concatenate([emb for _, emb in per_scale]).astype(np.float32, copy=False)
    )
    ts = torch.from_numpy(
        np.array(
            [[st, st + du] for subs, _ in per_scale for st, du in subs],
            dtype=np.float32,
        )
    )
    counts = torch.LongTensor([len(subs) for subs, _ in per_scale])
    oracle_k = (
        min(max(int(num_speakers), 1), n_base, MAX_SPEAKERS)
        if num_speakers is not None
        else -1
    )
    raw = SpeakerClustering(cuda=False).forward_infer(
        embeddings_in_scales=embs,
        timestamps_in_scales=ts,
        multiscale_segment_counts=counts,
        multiscale_weights=torch.ones(len(per_scale)),
        oracle_num_speakers=oracle_k,
        max_num_speakers=MAX_SPEAKERS,
        max_rp_threshold=MAX_RP_THRESHOLD,
        enhanced_count_thres=ENHANCED_COUNT_THRES,
        sparse_search_volume=SPARSE_SEARCH_VOLUME,
    ).numpy().astype(int)
    unique_ids = sorted(set(raw.tolist()))
    remap = {c: i for i, c in enumerate(unique_ids)}
    labels = np.array([remap[int(c)] for c in raw], dtype=int)
    return labels, len(unique_ids)


# --- MSDD pair scores --------------------------------------------------------------

def _add_pair_scores(speaker_probs: np.ndarray, scored: np.ndarray,
                     batch: list, preds) -> None:
    """Accumulate one decoder batch into per-step speaker scores. Each batch
    item is (pi, pj, lo, hi, seq, avg) and its prediction holds the per-step
    probabilities [:, 0] for pi and [:, 1] for pj. A speaker's scores are
    summed over the pairs it belongs to: every speaker takes part in the same
    number of pairs, so the sums compare directly across speakers."""
    for (pi, pj, lo, hi, _, _), p in zip(batch, preds):
        speaker_probs[lo:hi, pi] += p[:hi - lo, 0]
        speaker_probs[lo:hi, pj] += p[:hi - lo, 1]
        scored[lo:hi] = 1.0


def _turns_from_subsegments(base_subs: list[tuple[float, float]],
                            speaker_scores: np.ndarray) -> list[tuple[int, int, int]]:
    """Per-step speaker scores → (start_ms, end_ms, spk_1based) turns: each
    base-scale subsegment goes to its highest-scoring speaker, overlapping
    neighbours split at their midpoint (NeMo get_contiguous_stamps), and
    touching same-speaker spans merge (NeMo merge_stamps). With a single
    speaker there are no pairs to score and every step is theirs."""
    if not base_subs:
        return []
    main = np.argmax(speaker_scores, axis=1)
    lines = [[st, st + du, int(main[i])] for i, (st, du) in enumerate(base_subs)]
    contiguous = []
    for i in range(len(lines) - 1):
        st, en, spk = lines[i]
        next_st = lines[i + 1][0]
        if en > next_st:
            mid = (next_st + en) / 2.0
            lines[i + 1][0] = mid
            contiguous.append([st, mid, spk])
        else:
            contiguous.append([st, en, spk])
    contiguous.append(lines[-1])
    merged = []
    for st, en, spk in contiguous:
        if merged and merged[-1][1] == st and merged[-1][2] == spk:
            merged[-1][1] = en
        else:
            merged.append([st, en, spk])
    turns = [
        (int(round(st * 1000)), int(round(en * 1000)), spk + 1)
        for st, en, spk in merged
        if en > st
    ]
    turns.sort()
    return turns


# --- diarization entry point ------------------------------------------------------

def _diarize_impl(audio: np.ndarray, sessions: dict,
                  num_speakers: int | None = None) -> list:
    """Full pipeline → speaker turns as (start_ms, end_ms, spk_1based) — the
    contract the speaker-identification worker's mapping stage consumes.

    num_speakers: exact count from the UI combo (oracle_num_speakers), or
    None for automatic detection (capped at MAX_SPEAKERS)."""

    audio = np.asarray(audio, dtype=np.float32)

    # 1. speech activity (pyannote segmentation, batch-32)
    chunks = _sliding_chunks(audio)
    n_win = len(chunks)
    win_slots = np.empty((n_win, OUT_FRAMES, MAX_SLOTS), np.float32)
    for i in range(0, n_win, SEG_BATCH):
        b = np.stack(chunks[i:i + SEG_BATCH])
        if len(b) < SEG_BATCH:
            b = np.pad(b, ((0, SEG_BATCH - len(b)), (0, 0)))
        out = sessions["segmentation"].run(None, {"waveforms": b[:, None, :]})[0]
        for w in range(len(chunks[i:i + SEG_BATCH])):
            e = np.exp(out[w] - out[w].max(-1, keepdims=True))
            e /= e.sum(-1, keepdims=True)
            win_slots[i + w] = _powerset_to_slots(e[None])[0]
    fused = _fuse_windows(win_slots, n_win)
    dur = len(audio) / SR
    regions = _speech_regions(fused, dur)
    if not regions:
        return []

    # 2. multiscale titanet embeddings (5 scales inside speech regions, batch-32)
    feats_list, scale_counts, subs_by_scale = [], [], []
    for s in SCALES:
        subs = [
            sub
            for st, en in regions
            for sub in _subsegments(st, en - st, s, s / 2.0)
        ]
        subs_by_scale.append(subs)
        scale_counts.append(len(subs))
        for st, du in subs:
            wav = audio[int(round(st * SR)):int(round((st + du) * SR))]
            if len(wav) < 400:
                wav = np.pad(wav, (0, 400 - len(wav)))
            f, nv = _titanet_features(wav)
            feats_list.append((f, nv))
    if not subs_by_scale[-1] or not all(scale_counts):
        return []
    valid_list = [nv for (_, nv) in feats_list]
    feats_only = [f for (f, _) in feats_list]
    embeddings = np.empty((len(feats_only), 192), np.float32)
    for i in range(0, len(feats_only), TITANET_BATCH):
        b = list(feats_only[i:i + TITANET_BATCH])
        keep = len(b)
        while len(b) < TITANET_BATCH:
            b.append(np.zeros_like(b[0]))
        lengths = np.array(valid_list[i:i + TITANET_BATCH]
                           + [148] * (TITANET_BATCH - keep), dtype=np.int32)
        embeddings[i:i + keep] = sessions["titanet"].run(
            ["output_1"], {"audio_signal": np.stack(b), "length": lengths})[0][:keep]

    per_scale: list[tuple[list[tuple[float, float]], np.ndarray]] = []
    offset = 0
    for subs, cnt in zip(subs_by_scale, scale_counts):
        per_scale.append((subs, embeddings[offset:offset + cnt]))
        offset += cnt

    # 3. multi-scale NME-SC spectral clustering → dense 0..k-1 labels on base scale
    labels, k = _cluster_multiscale(per_scale, num_speakers=num_speakers)
    base_subs = per_scale[-1][0]
    t_steps = len(base_subs)

    # 4. base-scale sequence aligned across scales; 50-step split-window decoder
    #    with per-window speaker references (NeMo split_infer + get_range_average)
    speaker_scores = np.zeros((t_steps, k), np.float32)
    scored = np.zeros(t_steps, np.float32)
    if k > 1:
        seq = _align_multiscale_sequence(per_scale)

        def decoder_inputs():
            for pi in range(k):
                for pj in range(pi + 1, k):
                    for w0 in range(0, t_steps, SEQ_T):
                        hi = min(w0 + SEQ_T, t_steps)
                        win_seq = np.zeros((SEQ_T, len(SCALES), 192), np.float32)
                        win_seq[:hi - w0] = seq[w0:hi]
                        win_lab = labels[w0:hi]
                        avg = np.zeros((len(SCALES), 192, 2), np.float32)
                        for col, spk in ((0, pi), (1, pj)):
                            mask = win_lab == spk
                            if mask.any():
                                avg[:, :, col] = seq[w0:hi][mask].mean(axis=0)
                        yield pi, pj, w0, hi, win_seq, avg

        def run_decoder(batch) -> None:
            preds = sessions["decoder"].predict(
                np.stack([b[4] for b in batch]),
                np.stack([b[5] for b in batch]),
            )
            _add_pair_scores(speaker_scores, scored, batch, preds)

        batch = []
        for item in decoder_inputs():
            batch.append(item)
            if len(batch) == DECODER_BATCH:
                run_decoder(batch)
                batch = []
        if batch:
            run_decoder(batch)
        speaker_scores /= k - 1

    if os.getenv("BUZZ_DIARIZER_NPU_DEBUG"):
        logging.debug(
            "SDN debug: regions=%d steps=%d k=%d scores_mean=%.3f scores_max=%.3f",
            len(regions), t_steps, k,
            float(speaker_scores.mean()), float(speaker_scores.max()),
        )

    # 5. top-scoring speaker per step → contiguous merged turns (1-based ids)
    speaker_ts = _turns_from_subsegments(base_subs, speaker_scores)
    logging.debug("Speaker diarization NPU: %d turns across %d speakers",
                  len(speaker_ts), k)
    return speaker_ts


class NpuDiarizer:
    """The MSDD backend shaped like upstream's diarizer wrapper
    (whisper_diarization.diarization.MSDDDiarizer): construct with the target
    device — which opens and validates the two QNN contexts and loads the CPU
    decoder, failing fast exactly like the NeMo wrapper's model construction —
    then .diarize(audio, num_speakers) -> [(start_ms, end_ms, spk_1based)].
    `audio` accepts the same torch tensor (1, N) float32 16 kHz the widget
    hands the NeMo wrapper, or a numpy array.

    Sessions and the decoder are cached per process: a second NpuDiarizer
    instance reuses the ones already open."""

    def __init__(self, device=None):
        # `device` mirrors the NeMo wrapper's signature; the NPU is selected
        # by the QNN runtime and the decoder always runs on the CPU, so it is
        # intentionally ignored.
        self.device = device
        sessions = _sessions()
        sessions["decoder"] = _decoder()
        self._sessions = sessions
        _remove_retired_decoder()

    def diarize(self, audio, num_speakers: int | None = None) -> list:
        try:
            import torch
            if torch.is_tensor(audio):
                audio = audio.detach().cpu().numpy().flatten()
        except ImportError:
            audio = np.asarray(audio).flatten()
        return _diarize_impl(np.asarray(audio, dtype=np.float32),
                             self._sessions, num_speakers=num_speakers)


def create_diarizer(diarizer_name: str):
    """Backend factory for the identification worker: returns an NPU diarizer
    for the requested algorithm when its NPU assets are available, None when
    the NPU is unavailable (caller falls back to the legacy NeMo path), and
    raises a clear error for an unsupported diarizer name."""
    if diarizer_name == "msdd":
        if not is_available():
            _ensure_assets()  # download-on-first-use; no-op when present
        if not is_available():
            return None
        return NpuDiarizer()

    if diarizer_name == "nemotron":
        from buzz.transcriber import diarizer_nemotron_npu
        if not diarizer_nemotron_npu.is_available():
            diarizer_nemotron_npu._ensure_assets()
        if not diarizer_nemotron_npu.is_available():
            return None
        return diarizer_nemotron_npu.NemotronNpuDiarizer()

    if diarizer_name == "sortformer":
        from buzz.transcriber import diarizer_sortformer_npu
        if not diarizer_sortformer_npu.is_available():
            diarizer_sortformer_npu._ensure_assets()
        if not diarizer_sortformer_npu.is_available():
            return None
        return diarizer_sortformer_npu.SortformerNpuDiarizer()

    raise RuntimeError(
        f"The {diarizer_name} diarizer has no NPU implementation. "
        "Supported NPU diarizers: msdd, nemotron, sortformer.")


def diarizer_assets_dir(diarizer_name: str) -> Path | None:
    """Where the NPU assets of ``diarizer_name`` are expected, for error
    messages. None for a diarizer without an NPU implementation."""
    if diarizer_name == "msdd":
        return assets_dir()
    if diarizer_name == "nemotron":
        from buzz.transcriber import diarizer_nemotron_npu
        return diarizer_nemotron_npu.assets_dir()
    if diarizer_name == "sortformer":
        from buzz.transcriber import diarizer_sortformer_npu
        return diarizer_sortformer_npu.assets_dir()
    return None


def create_emissions_provider():
    """Factory for the identification worker's aligner acoustic pass: the
    transcription engine's compiled MMS-300m whole-graph on the NPU when it
    is configured (BUZZ_MMS_ALIGNER_DIR or the model-root default — the same
    asset the engine's word-timestamp arm uses), None otherwise. None sends
    the worker down upstream's CPU torch path unchanged; a failed load is
    logged and also returns None, since the CPU path always works."""
    try:
        from buzz.transcriber.whisper_npu import _NpuMmsEmissions

        return _NpuMmsEmissions.discover()
    except Exception:
        logging.warning(
            "NPU emissions provider unavailable, using the CPU aligner",
            exc_info=True)
        return None


def load_aligner_tokenizer():
    """The forced aligner's tokenizer — the only host-side model of the NPU
    emissions leg (the aligner glue uses the vocab; the acoustic model is
    the compiled graph). The same load the CPU path does inside its
    load_alignment_model, minus the torch model."""
    from buzz.transcriber.whisper_npu import _MMS_ALIGNER_MODEL_REPO

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        _MMS_ALIGNER_MODEL_REPO, word_delimiter_token=None)
