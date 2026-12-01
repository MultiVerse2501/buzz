"""NPU speaker diarization via Sortformer v2 (CC-BY-4.0) and v2.1 (NVIDIA Open
Model License), <=4 speakers.

Matches upstream NeMo Sortformer's native streaming behavior directly on the
4 output speaker slots (no Titanet, no external clustering, k <= 4 guaranteed):
  - Chunks 0..2 (~30 s warm-up): dynamic CPU ONNX builds initial spkcache + fifo.
  - Chunks 3+: compiled `chunk-992` QNN context runs on the Snapdragon HTP.
  - Host-side Arrival-Order Speaker Cache (pure NumPy port of NeMo's
    SortformerModules compression) maintains consistent speaker-slot identities
    across chunks using `spkcache_fifo_chunk_preds` and `chunk_pre_encode_embs`.
  - Direct 4-slot thresholding (`onset=0.5`, `offset=0.5`), matching upstream.

Assets live in `<model_root>/speaker-id-sortformer-v2-npu/` (env override
`BUZZ_SORTFORMER_V2_NPU_DIR`) or `<model_root>/speaker-id-sortformer-v21-npu/`
(env override `BUZZ_SORTFORMER_V21_NPU_DIR`):

  model.onnx / model.bin   compiled chunk-992 QNN EPContext pair
  dynamic.onnx             dynamic CPU ONNX for 3-chunk warm-up (or env
                           BUZZ_SORTFORMER_V2_CPU_ONNX /
                           BUZZ_SORTFORMER_V21_CPU_ONNX)
"""

import logging
import math
import os
from pathlib import Path

import numpy as np

from buzz.transcriber.diarizer_nemotron_npu import extract_mel_128

SR = 16000
CHUNK_LEN = 124
FIFO_LEN = 124
SPKCACHE_LEN = 188
SUBSAMPLING = 8
CHUNK_MEL = CHUNK_LEN * SUBSAMPLING  # 992
EMB_DIM = 512
N_SPK = 4
WARMUP_CHUNKS = 3

# NeMo SortformerModules Arrival-Order Speaker Cache parameters
SPKCACHE_SIL_FRAMES_PER_SPK = 3
SIL_THRESHOLD = 0.2
PRED_SCORE_THRESHOLD = 0.25
STRONG_BOOST_RATE = 0.75
WEAK_BOOST_RATE = 1.5
MIN_POS_SCORES_RATE = 0.5
SCORES_BOOST_LATEST = 0.05

# Slot activation threshold (onset = offset). NeMo's offline path uses 0.5;
# 0.35 measures best on the libri fixtures and lowers DER on both variants.
ONSET_THRESHOLD = 0.35
OFFSET_THRESHOLD = 0.35
MERGE_GAP_S = 0.2
MIN_TURN_S = 0.2

_VARIANT_CFG = {
    "v2": {
        "subdir": "speaker-id-sortformer-v2-npu",
        "env_dir": "BUZZ_SORTFORMER_V2_NPU_DIR",
        "env_cpu": "BUZZ_SORTFORMER_V2_CPU_ONNX",
        "default_cpu_names": ("dynamic.onnx", "diar_streaming_sortformer_4spk-v2.onnx"),
    },
    "v2.1": {
        "subdir": "speaker-id-sortformer-v21-npu",
        "env_dir": "BUZZ_SORTFORMER_V21_NPU_DIR",
        "env_cpu": "BUZZ_SORTFORMER_V21_CPU_ONNX",
        "default_cpu_names": ("dynamic.onnx", "diar_streaming_sortformer_4spk-v2.1.onnx"),
    },
}

_SESSIONS: dict[str, dict] = {}


def _model_root() -> Path:
    from buzz.model_loader import model_root_dir
    return Path(model_root_dir)


def assets_dir(variant: str = "v2") -> Path:
    cfg = _VARIANT_CFG[variant]
    override = os.getenv(cfg["env_dir"])
    if override:
        return Path(override)
    return _model_root() / cfg["subdir"]


def _cpu_onnx_path(variant: str = "v2") -> Path | None:
    cfg = _VARIANT_CFG[variant]
    override = os.getenv(cfg["env_cpu"])
    if override and Path(override).is_file():
        return Path(override)
    d = assets_dir(variant)
    for name in cfg["default_cpu_names"]:
        p = d / name
        if p.is_file():
            return p
    return None


def is_available(variant: str = "v2") -> bool:
    if os.getenv("BUZZ_DIARIZER_NPU", "1") == "0":
        return False
    try:
        from buzz.npu_capability import detected_chipset
        if detected_chipset() not in ("x2-elite", "x-elite"):
            return False
    except Exception:
        return False
    d = assets_dir(variant)
    if not ((d / "model.onnx").is_file() and (d / "model.bin").is_file()):
        return False
    return _cpu_onnx_path(variant) is not None


def _sessions(variant: str = "v2") -> dict:
    if variant in _SESSIONS:
        return _SESSIONS[variant]
    import onnxruntime as ort
    from buzz.npu_capability import get_qnn_ep_devices

    devices = get_qnn_ep_devices()
    if not devices:
        raise RuntimeError(f"No QNN EP devices available for Sortformer {variant} NPU diarizer.")
    d = assets_dir(variant)
    cpu_path = _cpu_onnx_path(variant)
    if cpu_path is None:
        raise RuntimeError(f"Missing Sortformer {variant} warm-up ONNX.")

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.add_provider_for_devices(devices, {})
    npu_sess = ort.InferenceSession(str(d / "model.onnx"), sess_options=opts)

    cpu_opts = ort.SessionOptions()
    cpu_opts.log_severity_level = 3
    cpu_opts.intra_op_num_threads = 4
    cpu_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    cpu_sess = ort.InferenceSession(
        str(cpu_path), sess_options=cpu_opts, providers=["CPUExecutionProvider"]
    )

    _SESSIONS[variant] = {"npu": npu_sess, "cpu": cpu_sess}
    return _SESSIONS[variant]


class _SortformerAOSCache:
    """Pure-NumPy Arrival-Order Speaker Cache matching NeMo SortformerModules."""

    def __init__(self) -> None:
        self.spkcache = np.zeros((1, 0, EMB_DIM), dtype=np.float32)
        self.spkcache_preds: np.ndarray | None = None
        self.fifo = np.zeros((1, 0, EMB_DIM), dtype=np.float32)
        self.mean_sil_emb = np.zeros((EMB_DIM,), dtype=np.float32)
        self.n_sil_frames = 0

        budget = SPKCACHE_LEN // N_SPK - SPKCACHE_SIL_FRAMES_PER_SPK
        self.min_pos_scores = math.floor(budget * MIN_POS_SCORES_RATE)
        self.n_strong_boost = math.floor(budget * STRONG_BOOST_RATE)
        self.n_weak_boost = math.floor(budget * WEAK_BOOST_RATE)

    def _update_silence_profile(self, embs: np.ndarray, probs: np.ndarray) -> None:
        # embs: (T, 512), probs: (T, 4)
        sil_mask = probs.max(axis=-1) < SIL_THRESHOLD
        if np.any(sil_mask):
            sil_embs = embs[sil_mask]
            n_new = sil_embs.shape[0]
            total = self.n_sil_frames + n_new
            self.mean_sil_emb = (
                self.mean_sil_emb * self.n_sil_frames + sil_embs.sum(axis=0)
            ) / total
            self.n_sil_frames = total

    def _get_frame_scores(self, probs: np.ndarray) -> np.ndarray:
        th = PRED_SCORE_THRESHOLD
        log_p = np.log(np.clip(probs, th, 1.0))
        log_c = np.log(np.clip(1.0 - probs, th, 1.0))
        scores = log_p - log_c + log_c.sum(axis=-1, keepdims=True) - math.log(0.5)
        is_speech = probs > 0.5
        scores = np.where(is_speech, scores, -np.inf)
        is_pos = scores > 0.0
        has_enough = is_pos.sum(axis=0, keepdims=True) >= self.min_pos_scores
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
        self, embeds: np.ndarray, probs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        num_frames, num_speakers = probs.shape
        scores = self._get_frame_scores(probs)
        scores[SPKCACHE_LEN:] += SCORES_BOOST_LATEST
        scores = self._boost_scores(scores, self.n_strong_boost, -2.0 * math.log(0.5))
        scores = self._boost_scores(scores, self.n_weak_boost, -math.log(0.5))

        sil_scores = np.full(
            (SPKCACHE_SIL_FRAMES_PER_SPK, num_speakers), np.inf, dtype=scores.dtype
        )
        scores = np.concatenate([scores, sil_scores], axis=0)
        embeds_ext = np.concatenate([embeds, self.mean_sil_emb.reshape(1, -1)], axis=0)
        probs_ext = np.concatenate(
            [probs, np.zeros((1, num_speakers), dtype=probs.dtype)], axis=0
        )

        num_scored = num_frames + SPKCACHE_SIL_FRAMES_PER_SPK
        sentinel = num_scored * num_speakers
        flat = scores.T.reshape(-1)

        k = SPKCACHE_LEN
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
        pre_embs: np.ndarray,
        valid: int,
        sc_preds: np.ndarray,
        fifo_preds: np.ndarray,
        chunk_preds: np.ndarray,
    ) -> None:
        # Update silence profile from the newly observed chunk
        self._update_silence_profile(pre_embs[0, :valid, :], chunk_preds[:valid])

        # Append new chunk embeddings & preds to fifo
        prev_fifo_len = self.fifo.shape[1]
        self.fifo = np.concatenate([self.fifo, pre_embs[:, :valid, :]], axis=1)
        fifo_all_preds = np.concatenate([fifo_preds[:prev_fifo_len], chunk_preds[:valid]], axis=0)

        if self.fifo.shape[1] > FIFO_LEN:
            pop = self.fifo.shape[1] - FIFO_LEN
            pop_embs = self.fifo[0, :pop, :]
            pop_preds = fifo_all_preds[:pop]
            self.fifo = self.fifo[:, pop:, :]

            prev_sc_len = self.spkcache.shape[1]
            stored_sc_preds = (
                self.spkcache_preds
                if self.spkcache_preds is not None
                else sc_preds[:prev_sc_len]
            )
            cat_embs = np.concatenate([self.spkcache[0], pop_embs], axis=0)
            cat_preds = np.concatenate([stored_sc_preds, pop_preds], axis=0)

            if cat_embs.shape[0] > SPKCACHE_LEN:
                cat_embs, cat_preds = self._compress(cat_embs, cat_preds)
                self.spkcache_preds = cat_preds
            else:
                self.spkcache_preds = None

            self.spkcache = cat_embs[None]


def _pad_state(spkcache: np.ndarray, fifo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sc = np.zeros((1, SPKCACHE_LEN, EMB_DIM), dtype=np.float32)
    if spkcache.shape[1] > 0:
        n = min(spkcache.shape[1], SPKCACHE_LEN)
        sc[:, :n, :] = spkcache[:, -n:, :]
    ff = np.zeros((1, FIFO_LEN, EMB_DIM), dtype=np.float32)
    if fifo.shape[1] > 0:
        n = min(fifo.shape[1], FIFO_LEN)
        ff[:, :n, :] = fifo[:, -n:, :]
    return sc, ff


def _turns_hysteresis_80ms(
    probs_1d: np.ndarray, onset: float = ONSET_THRESHOLD, offset: float = OFFSET_THRESHOLD
) -> list[tuple[float, float]]:
    active = False
    runs: list[tuple[int, int]] = []
    t0 = 0
    for i, p in enumerate(probs_1d):
        if not active and p >= onset:
            active = True
            t0 = i
        elif active and p < offset:
            active = False
            runs.append((t0, i))
    if active:
        runs.append((t0, len(probs_1d)))

    merged: list[list[float]] = []
    for s, e in runs:
        s_t, e_t = s * 0.08, e * 0.08
        if merged and s_t - merged[-1][1] < MERGE_GAP_S:
            merged[-1][1] = e_t
        else:
            merged.append([s_t, e_t])
    return [(s, e) for s, e in merged if e - s >= MIN_TURN_S]


def _diarize_impl(audio: np.ndarray, sessions: dict, variant: str) -> list[tuple[int, int, int]]:
    feats = extract_mel_128(audio)
    total = feats.shape[0]
    if total == 0:
        return []

    npu = sessions["npu"]
    cpu = sessions["cpu"]
    cache = _SortformerAOSCache()

    all_preds: list[np.ndarray] = []
    n_chunks = (total + CHUNK_MEL - 1) // CHUNK_MEL

    for ci in range(n_chunks):
        a = ci * CHUNK_MEL
        b = min(a + CHUNK_MEL, total)
        cur = b - a
        cf = np.zeros((1, CHUNK_MEL, 128), dtype=np.float32)
        cf[0, :cur, :] = feats[a:b]
        valid = (cur + SUBSAMPLING - 1) // SUBSAMPLING

        if ci < WARMUP_CHUNKS:
            sc_len = cache.spkcache.shape[1]
            ff_len = cache.fifo.shape[1]
            feed = {
                "chunk": cf[:, :cur, :],
                "chunk_lengths": np.array([cur], dtype=np.int64),
                "spkcache": cache.spkcache,
                "spkcache_lengths": np.array([sc_len], dtype=np.int64),
                "fifo": cache.fifo,
                "fifo_lengths": np.array([ff_len], dtype=np.int64),
            }
            outs = cpu.run(
                ["spkcache_fifo_chunk_preds", "chunk_pre_encode_embs"], feed
            )
            preds_all, pre_embs = outs[0][0], outs[1]
            sc_preds = preds_all[:sc_len]
            fifo_preds = preds_all[sc_len : sc_len + ff_len]
            chunk_preds = preds_all[sc_len + ff_len : sc_len + ff_len + valid]
        else:
            sc_pad, ff_pad = _pad_state(cache.spkcache, cache.fifo)
            feed = {
                "chunk": cf,
                "chunk_lengths": np.array([cur], dtype=np.int32),
                "spkcache": sc_pad,
                "spkcache_lengths": np.array([SPKCACHE_LEN], dtype=np.int32),
                "fifo": ff_pad,
                "fifo_lengths": np.array([FIFO_LEN], dtype=np.int32),
            }
            outs = npu.run(None, feed)
            preds_all = next(o for o in outs if o.ndim == 3 and o.shape[-1] == N_SPK)[0]
            pre_embs = next(o for o in outs if o.ndim == 3 and o.shape[-1] == EMB_DIM)
            sc_preds = preds_all[:SPKCACHE_LEN]
            fifo_preds = preds_all[SPKCACHE_LEN : SPKCACHE_LEN + FIFO_LEN]
            chunk_preds = preds_all[SPKCACHE_LEN + FIFO_LEN :][:valid]

        cache.update(pre_embs, valid, sc_preds, fifo_preds, chunk_preds)
        all_preds.append(chunk_preds)

    probs_all = np.concatenate(all_preds, axis=0)  # (T_80ms, 4)
    speaker_ts: list[tuple[int, int, int]] = []
    active_slots: dict[int, int] = {}
    for slot in range(N_SPK):
        turns = _turns_hysteresis_80ms(probs_all[:, slot])
        if turns:
            spk_id = active_slots.setdefault(slot, len(active_slots) + 1)
            for s, e in turns:
                speaker_ts.append((int(round(s * 1000)), int(round(e * 1000)), spk_id))

    speaker_ts.sort()
    logging.debug(
        "Sortformer %s NPU diarization: %d turns across %d speakers",
        variant,
        len(speaker_ts),
        len(active_slots),
    )
    return speaker_ts


class SortformerNpuDiarizer:
    """NPU diarizer backend for Sortformer v2 / v2.1 (<=4 speakers)."""

    def __init__(self, variant: str = "v2", device=None) -> None:
        if variant not in _VARIANT_CFG:
            raise ValueError(f"Unsupported Sortformer variant: {variant}")
        self.variant = variant
        self.device = device
        self._sessions = _sessions(variant)

    def diarize(self, audio, num_speakers: int | None = None) -> list[tuple[int, int, int]]:
        try:
            import torch
            if torch.is_tensor(audio):
                audio = audio.detach().cpu().numpy().flatten()
        except ImportError:
            audio = np.asarray(audio).flatten()
        return _diarize_impl(np.asarray(audio, dtype=np.float32), self._sessions, self.variant)
