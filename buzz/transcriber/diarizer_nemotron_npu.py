"""NPU speaker diarization via Nemotron-3-Diarization (OpenMDW-1.1, <=8 speakers).

Runs the compiled step-3040 QNN context on the Snapdragon HTP alongside a
lightweight 2.1 MB CPU ONNX embedder (`embedder.onnx`), `silence_embeds.npy`,
and a pure-NumPy Arrival-Order Speaker Cache — no PyTorch or transformers
runtime dependency.

Assets live in `<model_root>/speaker-id-nemotron-npu/` (or
`BUZZ_NEMOTRON_NPU_DIR`):

  model.onnx / model.bin   compiled step-3040 QNN EPContext pair
  embedder.onnx            audio_tower.embedder (1, 3040, 128) -> (1, 380, 512)
  silence_embeds.npy       (512,) float32 silence embedding for cache compression
"""

import logging
import math
import os
from pathlib import Path

import numpy as np

SR = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 128
PREEMPH = 0.97
LOG_ZERO_GUARD = 5.960464478e-8  # 2**-24
FMIN, FMAX = 0.0, 8000.0

WINDOW_MEL = 3040
CHUNK_MEL = 2720
PREFIX = 528
SUBSAMPLING = 8
N_SPEAKERS = 8
EMB_DIM = 512

SPEAKER_CACHE_LENGTH = 264
FIFO_LENGTH = 264
SPEAKER_CACHE_UPDATE_PERIOD = 222
NUM_SILENCE_FRAMES = 1
PREDICTION_SCORE_THRESHOLD = 0.25
LATEST_FRAMES_SCORE_BOOST = 0.05
MIN_POSITIVE_SCORES_RATE = 0.5
STRONG_BOOST_RATE = 0.75
WEAK_BOOST_RATE = 1.5

MERGE_GAP_S = 0.2
MIN_TURN_S = 0.2

ASSET_SUBDIR = "speaker-id-nemotron-npu"
ASSET_FILES = ("model.onnx", "model.bin", "embedder.onnx", "silence_embeds.npy")

# Placeholder registry rows for download-on-first-use (same {file, sha256,
# zip_bytes} shape as SPEAKER_ID_NPU_ASSETS). Empty sha256 / zip_bytes == 0
# marks a row as unhosted; _ensure_assets() skips downloading until real
# release hashes are populated.
NEMOTRON_NPU_ASSETS = {
    "x2-elite": {
        "file": "speaker-id-nemotron-npu-x2-elite-qairt250.zip",
        "sha256": "",
        "zip_bytes": 0,
    },
    "x-elite": {
        "file": "speaker-id-nemotron-npu-x-elite-qairt250.zip",
        "sha256": "",
        "zip_bytes": 0,
    },
}

_MEL_FB: np.ndarray | None = None
_SESSIONS: dict | None = None


def _hz_to_mel_slaney(hz: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if hz >= min_log_hz:
        return min_log_mel + math.log(hz / min_log_hz) / logstep
    return hz / f_sp


def _mel_to_hz_slaney(mel: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if mel >= min_log_mel:
        return min_log_hz * math.exp(logstep * (mel - min_log_mel))
    return f_sp * mel


def _mel_filterbank() -> np.ndarray:
    global _MEL_FB
    if _MEL_FB is not None:
        return _MEL_FB
    freq_bins = N_FFT // 2 + 1
    fb = np.zeros((N_MELS, freq_bins), dtype=np.float32)
    fftfreqs = np.arange(freq_bins, dtype=np.float64) * SR / N_FFT
    m0, m1 = _hz_to_mel_slaney(FMIN), _hz_to_mel_slaney(FMAX)
    mel_f = np.array(
        [_mel_to_hz_slaney(m0 + (m1 - m0) * i / (N_MELS + 1)) for i in range(N_MELS + 2)],
        dtype=np.float64,
    )
    fdiff = np.diff(mel_f)
    enorm = 2.0 / (mel_f[2 : N_MELS + 2] - mel_f[:N_MELS])
    for i in range(N_MELS):
        lower = (fftfreqs - mel_f[i]) / fdiff[i]
        upper = -(fftfreqs - mel_f[i + 2]) / fdiff[i + 1]
        fb[i] = np.clip(np.minimum(lower, upper), 0.0, None) * enorm[i]
    _MEL_FB = fb
    return fb


def extract_mel_128(wav: np.ndarray) -> np.ndarray:
    """128-bin Slaney-normed log-mel features (T, 128) float32 matching
    Nemotron-3 and Sortformer v2/v2.1."""
    x = np.asarray(wav, dtype=np.float32).flatten()
    if x.size == 0:
        return np.zeros((0, N_MELS), dtype=np.float32)
    x = np.concatenate([x[:1], x[1:] - PREEMPH * x[:-1]])
    pad = N_FFT // 2
    x = np.pad(x, (pad, pad), mode="constant")
    n_frames = 1 + (len(x) - N_FFT) // HOP_LENGTH
    if n_frames <= 0:
        return np.zeros((0, N_MELS), dtype=np.float32)
    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, N_FFT), strides=(HOP_LENGTH * stride, stride)
    )
    win = np.zeros(N_FFT, dtype=np.float32)
    left = (N_FFT - WIN_LENGTH) // 2
    win[left : left + WIN_LENGTH] = np.hanning(WIN_LENGTH + 1)[:-1].astype(np.float32)
    spec = np.fft.rfft(frames * win[None, :], n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = power @ _mel_filterbank().T
    return np.log(mel + LOG_ZERO_GUARD).astype(np.float32)


class _SpeakerCache:
    """Pure-NumPy port of Nemotron3DiarizationSpeakerCache."""

    def __init__(self) -> None:
        self.fifo_length = FIFO_LENGTH
        self.speaker_cache_update_period = SPEAKER_CACHE_UPDATE_PERIOD
        self.speaker_cache_length = SPEAKER_CACHE_LENGTH
        self.num_silence_frames = NUM_SILENCE_FRAMES
        self.prediction_score_threshold = PREDICTION_SCORE_THRESHOLD
        self.latest_frames_score_boost = LATEST_FRAMES_SCORE_BOOST
        self.num_speakers = N_SPEAKERS
        self.subsampling_factor = SUBSAMPLING

        budget = self.speaker_cache_length // self.num_speakers - self.num_silence_frames
        self.min_positive_scores = math.floor(budget * MIN_POSITIVE_SCORES_RATE)
        self.num_strong_boosted_frames = math.floor(budget * STRONG_BOOST_RATE)
        self.num_weak_boosted_frames = math.floor(budget * WEAK_BOOST_RATE)

        self.embeds = np.zeros((self.speaker_cache_length, EMB_DIM), dtype=np.float32)
        self.probs = np.zeros((self.speaker_cache_length, self.num_speakers), dtype=np.float32)
        self.fifo = np.zeros((self.fifo_length, EMB_DIM), dtype=np.float32)
        self.num_cache_frames = 0
        self.num_fifo_frames = 0
        self.is_compressed = False

    def get_prefix(self) -> np.ndarray:
        if self.num_cache_frames or self.num_fifo_frames:
            return np.concatenate(
                [self.embeds[: self.num_cache_frames], self.fifo[: self.num_fifo_frames]],
                axis=0,
            )
        return np.zeros((0, EMB_DIM), dtype=np.float32)

    def _pool_probs(self, logits: np.ndarray) -> np.ndarray:
        # logits: (T_in * 8, 8) -> (T_in, 8) via sigmoid + 8x mean pool
        f = self.subsampling_factor
        n_enc = logits.shape[0] // f
        sig = 1.0 / (1.0 + np.exp(-np.clip(logits[: n_enc * f].astype(np.float64), -60.0, 60.0)))
        return sig.reshape(n_enc, f, self.num_speakers).mean(axis=1).astype(np.float32)

    def _num_popped_frames(self, num_fifo: int) -> int:
        if num_fifo <= self.fifo_length:
            return 0
        return min(max(self.speaker_cache_update_period, num_fifo - self.fifo_length), num_fifo)

    def _get_frame_scores(self, probs: np.ndarray) -> np.ndarray:
        th = self.prediction_score_threshold
        log_p = np.log(np.clip(probs, th, 1.0))
        log_c = np.log(np.clip(1.0 - probs, th, 1.0))
        scores = log_p - log_c + log_c.sum(axis=-1, keepdims=True) - math.log(0.5)
        is_speech = probs > 0.5
        scores = np.where(is_speech, scores, -np.inf)
        is_pos = scores > 0.0
        has_enough = is_pos.sum(axis=0, keepdims=True) >= self.min_positive_scores
        scores = np.where((~is_pos) & is_speech & has_enough, -np.inf, scores)
        return scores

    @staticmethod
    def _boost_scores(scores: np.ndarray, num_boosted: int, boost: float) -> np.ndarray:
        if num_boosted <= 0:
            return scores
        k = min(num_boosted, scores.shape[0])
        out = scores.copy()
        for spk in range(scores.shape[1]):
            idx = np.argpartition(out[:, spk], -k)[-k:]
            out[idx, spk] += boost
        return out

    def _compress(
        self, embeds: np.ndarray, probs: np.ndarray, silence_embeds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        num_frames, num_speakers = probs.shape
        scores = self._get_frame_scores(probs)
        scores[self.speaker_cache_length :] += self.latest_frames_score_boost
        scores = self._boost_scores(scores, self.num_strong_boosted_frames, -2.0 * math.log(0.5))
        scores = self._boost_scores(scores, self.num_weak_boosted_frames, -math.log(0.5))

        sil_scores = np.full((self.num_silence_frames, num_speakers), np.inf, dtype=scores.dtype)
        scores = np.concatenate([scores, sil_scores], axis=0)
        embeds_ext = np.concatenate([embeds, silence_embeds.reshape(1, -1)], axis=0)
        probs_ext = np.concatenate([probs, np.zeros((1, num_speakers), dtype=probs.dtype)], axis=0)

        num_scored = num_frames + self.num_silence_frames
        sentinel = num_scored * num_speakers
        flat = scores.T.reshape(-1)

        k = self.speaker_cache_length
        topk_idx = np.argpartition(flat, -k)[-k:]
        topk_sc = flat[topk_idx]
        topk_idx = np.where(topk_sc == -np.inf, sentinel, topk_idx)
        topk_idx.sort()
        frame_idx = np.where(
            topk_idx == sentinel, num_frames, np.minimum(topk_idx % num_scored, num_frames)
        )
        return embeds_ext[frame_idx], probs_ext[frame_idx]

    def update(
        self,
        chunk_input_embeds: np.ndarray,
        chunk_logits: np.ndarray,
        silence_embeds: np.ndarray,
        num_chunk_frames: int,
    ) -> None:
        nc, nf = self.num_cache_frames, self.num_fifo_frames
        probs = self._pool_probs(chunk_logits)
        chunk_start = nc + nf
        chunk_embeds = chunk_input_embeds[chunk_start : chunk_start + num_chunk_frames]
        fifo_embeds = np.concatenate([self.fifo[:nf], chunk_embeds], axis=0)

        num_popped = self._num_popped_frames(fifo_embeds.shape[0])
        if num_popped:
            fifo_probs = probs[nc : nc + fifo_embeds.shape[0]]
            stored_probs = self.probs[:nc] if self.is_compressed else probs[:nc]
            cache_embeds = np.concatenate([self.embeds[:nc], fifo_embeds[:num_popped]], axis=0)
            cache_probs = np.concatenate([stored_probs, fifo_probs[:num_popped]], axis=0)
            fifo_embeds = fifo_embeds[num_popped:]

            if cache_embeds.shape[0] > self.speaker_cache_length:
                cache_embeds, cache_probs = self._compress(
                    cache_embeds, cache_probs, silence_embeds
                )
                self.is_compressed = True
            self.num_cache_frames = cache_embeds.shape[0]
            self.embeds[: self.num_cache_frames] = cache_embeds
            self.probs[: self.num_cache_frames] = cache_probs

        self.num_fifo_frames = fifo_embeds.shape[0]
        self.fifo[: self.num_fifo_frames] = fifo_embeds


def _model_root() -> Path:
    from buzz.model_loader import model_root_dir
    return Path(model_root_dir)


def assets_dir() -> Path:
    override = os.getenv("BUZZ_NEMOTRON_NPU_DIR")
    if override:
        return Path(override)
    return _model_root() / ASSET_SUBDIR


def is_available() -> bool:
    if os.getenv("BUZZ_DIARIZER_NPU", "1") == "0":
        return False
    try:
        from buzz.npu_capability import detected_chipset
        if detected_chipset() not in ("x2-elite", "x-elite"):
            return False
    except Exception:
        return False
    d = assets_dir()
    return all((d / f).is_file() for f in ASSET_FILES)


def _ensure_assets() -> bool:
    """Download-on-first-use for the Nemotron-3 NPU bundle (no-op when present
    or when the chipset row is still an unhosted placeholder)."""
    if os.getenv("BUZZ_DIARIZER_NPU", "1") == "0":
        return False
    try:
        from buzz.npu_capability import detected_chipset
        chipset = detected_chipset()
        if chipset not in NEMOTRON_NPU_ASSETS:
            return False
    except Exception:
        return False
    if all((assets_dir() / f).is_file() for f in ASSET_FILES):
        return True
    asset = NEMOTRON_NPU_ASSETS[chipset]
    if not asset.get("sha256") or asset.get("zip_bytes", 0) <= 0:
        logging.debug(
            "Nemotron-3 NPU asset row for %s is a placeholder (not hosted yet)",
            chipset,
        )
        return False
    try:
        from buzz.model_loader import (
            download_npu_asset_zip,
            extract_npu_asset_zip,
            npu_asset_url,
        )

        d = assets_dir()
        os.makedirs(d.parent, exist_ok=True)
        zip_path = str(d.parent / asset["file"])
        if not os.path.isfile(zip_path):
            if not download_npu_asset_zip(
                npu_asset_url(asset["file"]),
                zip_path,
                asset["sha256"],
                asset["zip_bytes"],
            ):
                return False
        if not extract_npu_asset_zip(zip_path, str(d)):
            return False
    except Exception:
        logging.warning("Nemotron-3 NPU asset provisioning failed", exc_info=True)
        return False
    return is_available()


def _sessions() -> dict:
    global _SESSIONS
    if _SESSIONS is not None:
        return _SESSIONS
    import onnxruntime as ort
    from buzz.npu_capability import get_qnn_ep_devices

    devices = get_qnn_ep_devices()
    if not devices:
        raise RuntimeError("No QNN EP devices available for Nemotron-3 NPU diarizer.")
    d = assets_dir()
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.add_provider_for_devices(devices, {})
    npu_sess = ort.InferenceSession(str(d / "model.onnx"), sess_options=opts)

    cpu_opts = ort.SessionOptions()
    cpu_opts.log_severity_level = 3
    cpu_opts.intra_op_num_threads = 1
    cpu_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    emb_sess = ort.InferenceSession(
        str(d / "embedder.onnx"), sess_options=cpu_opts, providers=["CPUExecutionProvider"]
    )
    silence = np.load(str(d / "silence_embeds.npy")).astype(np.float32)
    _SESSIONS = {"npu": npu_sess, "embedder": emb_sess, "silence": silence}
    return _SESSIONS


def _diarize_impl(audio: np.ndarray, sessions: dict) -> list[tuple[int, int, int]]:
    feats = extract_mel_128(audio)
    total = feats.shape[0]
    if total == 0:
        return []

    npu = sessions["npu"]
    embedder = sessions["embedder"]
    silence = sessions["silence"]
    cache = _SpeakerCache()

    n_chunks = (total + WINDOW_MEL - 1) // WINDOW_MEL
    all_probs = []
    for ci in range(n_chunks):
        a = ci * WINDOW_MEL
        b = min(a + WINDOW_MEL, total)
        mel_c = np.zeros((WINDOW_MEL, N_MELS), dtype=np.float32)
        mel_c[: b - a] = feats[a:b]

        chunk_embeds = embedder.run(None, {"mel": mel_c[None]})[0][0]  # (380, 512)
        n_valid = (b - a + SUBSAMPLING - 1) // SUBSAMPLING

        cached = cache.get_prefix()
        L = cached.shape[0]
        pe = np.zeros((PREFIX, EMB_DIM), dtype=np.float32)
        if L:
            pe[PREFIX - L :] = cached
        pm = np.zeros((PREFIX,), dtype=np.int32)
        if L:
            pm[PREFIX - L :] = 1

        gl = npu.run(
            None,
            {
                "mel": mel_c[None],
                "prefix_embeds": pe[None],
                "prefix_mask": pm[None],
            },
        )[0][0]  # (7264, 8) raw logits

        prefix_logits = gl[(PREFIX - L) * SUBSAMPLING : PREFIX * SUBSAMPLING]
        chunk_logits = gl[PREFIX * SUBSAMPLING : PREFIX * SUBSAMPLING + n_valid * SUBSAMPLING]
        logits_orig = np.concatenate([prefix_logits, gl[PREFIX * SUBSAMPLING :]], axis=0)
        chunk_input = np.concatenate([cached, chunk_embeds], axis=0)

        cache.update(
            chunk_input,
            logits_orig,
            silence,
            num_chunk_frames=min(CHUNK_MEL // SUBSAMPLING, n_valid),
        )
        probs = 1.0 / (1.0 + np.exp(-np.clip(chunk_logits.astype(np.float64), -60.0, 60.0)))
        all_probs.append(probs.reshape(-1, N_SPEAKERS))

    probs_all = np.concatenate(all_probs, axis=0)
    amax80 = probs_all.argmax(axis=1)[::SUBSAMPLING]
    frames = amax80[:, None] == np.arange(N_SPEAKERS)[None, :]

    speaker_ts: list[tuple[int, int, int]] = []
    active_slots: dict[int, int] = {}
    for slot in range(N_SPEAKERS):
        on = frames[:, slot]
        runs: list[tuple[int, int]] = []
        t0: int | None = None
        for i, v in enumerate(on):
            if v and t0 is None:
                t0 = i
            elif not v and t0 is not None:
                runs.append((t0, i))
                t0 = None
        if t0 is not None:
            runs.append((t0, len(on)))

        merged: list[list[float]] = []
        for s, e in runs:
            s_t, e_t = s * 0.08, e * 0.08
            if merged and s_t - merged[-1][1] < MERGE_GAP_S:
                merged[-1][1] = e_t
            else:
                merged.append([s_t, e_t])

        turns = [(s, e) for s, e in merged if e - s >= MIN_TURN_S]
        if turns:
            spk_id = active_slots.setdefault(slot, len(active_slots) + 1)
            for s, e in turns:
                speaker_ts.append((int(round(s * 1000)), int(round(e * 1000)), spk_id))

    speaker_ts.sort()
    logging.debug(
        "Nemotron-3 NPU diarization: %d turns across %d speakers",
        len(speaker_ts),
        len(active_slots),
    )
    return speaker_ts


class NemotronNpuDiarizer:
    """NPU diarizer backend for Nemotron-3-Diarization (<=8 speakers)."""

    def __init__(self, device=None) -> None:
        self.device = device
        self._sessions = _sessions()

    def diarize(self, audio, num_speakers: int | None = None) -> list[tuple[int, int, int]]:
        try:
            import torch
            if torch.is_tensor(audio):
                audio = audio.detach().cpu().numpy().flatten()
        except ImportError:
            audio = np.asarray(audio).flatten()
        return _diarize_impl(np.asarray(audio, dtype=np.float32), self._sessions)
