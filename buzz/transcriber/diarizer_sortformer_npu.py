"""Full-NPU speaker diarization via Sortformer v2 (CC-BY-4.0) and v2.1 (NVIDIA
Open Model License), <=4 speakers.

Runs 100% on the Snapdragon HTP (no CPU ONNX warm-up model, no Titanet, no
external clustering, k <= 4 guaranteed):
  - Cold-start (first <= 29.76 s / 2976 mel frames): one call to the compiled
    `coldstart-2976` QNN context populates `spkcache` (188) and `fifo` (124).
  - Steady-state (chunks 3+): compiled `chunk-992` QNN context runs on the HTP.
  - Host-side Arrival-Order Speaker Cache (pure NumPy port of NeMo's
    SortformerModules compression) maintains consistent speaker-slot identities
    across chunks using `spkcache_fifo_chunk_preds` and `chunk_pre_encode_embs`.
  - Direct 4-slot thresholding (`onset = offset = 0.35`).

Assets live in `<model_root>/speaker-id-sortformer-v2-npu/` (env override
`BUZZ_SORTFORMER_V2_NPU_DIR`) or `<model_root>/speaker-id-sortformer-v21-npu/`
(env override `BUZZ_SORTFORMER_V21_NPU_DIR`):

  model.onnx / model.bin          compiled chunk-992 QNN EPContext pair
  coldstart.onnx / coldstart.bin  compiled coldstart-2976 QNN EPContext pair
                                  (or separate dir via
                                   BUZZ_SORTFORMER_V2_COLDSTART_DIR /
                                   BUZZ_SORTFORMER_V21_COLDSTART_DIR containing
                                   model.onnx + model.bin)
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
COLDSTART_CHUNKS = 3
COLDSTART_MEL = COLDSTART_CHUNKS * CHUNK_MEL  # 2976
EMB_DIM = 512
N_SPK = 4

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

# Placeholder registry rows for download-on-first-use (same {file, sha256,
# zip_bytes} shape as SPEAKER_ID_NPU_ASSETS). Empty sha256 / zip_bytes == 0
# marks a row as unhosted; _ensure_assets() skips downloading until real
# release hashes are populated.
SORTFORMER_V2_NPU_ASSETS = {
    "x2-elite": {
        "file": "speaker-id-sortformer-v2-npu-x2-elite-qairt250.zip",
        "sha256": "",
        "zip_bytes": 0,
    },
    "x-elite": {
        "file": "speaker-id-sortformer-v2-npu-x-elite-qairt250.zip",
        "sha256": "",
        "zip_bytes": 0,
    },
}

SORTFORMER_V21_NPU_ASSETS = {
    "x2-elite": {
        "file": "speaker-id-sortformer-v21-npu-x2-elite-qairt250.zip",
        "sha256": "",
        "zip_bytes": 0,
    },
    "x-elite": {
        "file": "speaker-id-sortformer-v21-npu-x-elite-qairt250.zip",
        "sha256": "",
        "zip_bytes": 0,
    },
}

_VARIANT_CFG = {
    "v2": {
        "subdir": "speaker-id-sortformer-v2-npu",
        "env_dir": "BUZZ_SORTFORMER_V2_NPU_DIR",
        "env_coldstart": "BUZZ_SORTFORMER_V2_COLDSTART_DIR",
        "assets": SORTFORMER_V2_NPU_ASSETS,
    },
    "v2.1": {
        "subdir": "speaker-id-sortformer-v21-npu",
        "env_dir": "BUZZ_SORTFORMER_V21_NPU_DIR",
        "env_coldstart": "BUZZ_SORTFORMER_V21_COLDSTART_DIR",
        "assets": SORTFORMER_V21_NPU_ASSETS,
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


def _coldstart_onnx_path(variant: str = "v2") -> Path | None:
    cfg = _VARIANT_CFG[variant]
    override = os.getenv(cfg["env_coldstart"])
    if override:
        cd = Path(override)
        if (cd / "model.onnx").is_file() and (cd / "model.bin").is_file():
            return cd / "model.onnx"
        if (cd / "coldstart.onnx").is_file() and (cd / "coldstart.bin").is_file():
            return cd / "coldstart.onnx"
        return None
    d = assets_dir(variant)
    if (d / "coldstart.onnx").is_file() and (d / "coldstart.bin").is_file():
        return d / "coldstart.onnx"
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
    return _coldstart_onnx_path(variant) is not None


def _ensure_assets(variant: str = "v2") -> bool:
    """Download-on-first-use for a Sortformer NPU bundle (no-op when present
    or when the chipset row is still an unhosted placeholder)."""
    if os.getenv("BUZZ_DIARIZER_NPU", "1") == "0":
        return False
    assets_map = _VARIANT_CFG[variant]["assets"]
    try:
        from buzz.npu_capability import detected_chipset
        chipset = detected_chipset()
        if chipset not in assets_map:
            return False
    except Exception:
        return False
    if is_available(variant):
        return True
    asset = assets_map[chipset]
    if not asset.get("sha256") or asset.get("zip_bytes", 0) <= 0:
        logging.debug(
            "Sortformer %s NPU asset row for %s is a placeholder (not hosted yet)",
            variant,
            chipset,
        )
        return False
    try:
        from buzz.model_loader import (
            download_npu_asset_zip,
            extract_npu_asset_zip,
            npu_asset_url,
        )

        d = assets_dir(variant)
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
        logging.warning(
            "Sortformer %s NPU asset provisioning failed", variant, exc_info=True
        )
        return False
    return is_available(variant)


def _read_geometry(cold_sess, steady_sess) -> dict:
    """Derive all tensor dimensions from the loaded ONNX/QNN sessions so the
    driver adapts automatically to any compiled Sortformer geometry."""
    cold_in = {inp.name: inp.shape for inp in cold_sess.get_inputs()}
    steady_in = {inp.name: inp.shape for inp in steady_sess.get_inputs()}
    steady_out = [out.shape for out in steady_sess.get_outputs()]

    cold_mel = int(cold_in["chunk"][1])
    n_mels = int(steady_in["chunk"][2])
    chunk_mel = int(steady_in["chunk"][1])
    spkcache_len = int(steady_in["spkcache"][1])
    fifo_len = int(steady_in["fifo"][1])
    emb_dim = int(steady_in["spkcache"][2])
    cold_sc_rows = int(cold_in["spkcache"][1])
    cold_ff_rows = int(cold_in["fifo"][1])

    emb_out = next(s for s in steady_out if len(s) == 3 and int(s[2]) == emb_dim)
    pred_out = next(s for s in steady_out if len(s) == 3 and int(s[2]) != emb_dim)
    chunk_len = int(emb_out[1])
    n_spk = int(pred_out[2])
    subsampling = chunk_mel // chunk_len

    return {
        "cold_mel": cold_mel,
        "chunk_mel": chunk_mel,
        "n_mels": n_mels,
        "spkcache_len": spkcache_len,
        "fifo_len": fifo_len,
        "emb_dim": emb_dim,
        "cold_sc_rows": cold_sc_rows,
        "cold_ff_rows": cold_ff_rows,
        "chunk_len": chunk_len,
        "n_spk": n_spk,
        "subsampling": subsampling,
    }


def _sessions(variant: str = "v2") -> dict:
    if variant in _SESSIONS:
        return _SESSIONS[variant]
    import onnxruntime as ort
    from buzz.npu_capability import get_qnn_ep_devices

    devices = get_qnn_ep_devices()
    if not devices:
        raise RuntimeError(f"No QNN EP devices available for Sortformer {variant} NPU diarizer.")
    d = assets_dir(variant)
    cold_path = _coldstart_onnx_path(variant)
    if cold_path is None:
        raise RuntimeError(f"Missing Sortformer {variant} cold-start NPU context.")

    def _open_qnn(path: Path) -> "ort.InferenceSession":
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.add_provider_for_devices(devices, {})
        return ort.InferenceSession(str(path), sess_options=opts)

    cold_sess = _open_qnn(cold_path)
    steady_sess = _open_qnn(d / "model.onnx")
    _SESSIONS[variant] = {
        "coldstart": cold_sess,
        "npu": steady_sess,
        "geom": _read_geometry(cold_sess, steady_sess),
    }
    return _SESSIONS[variant]


class _SortformerAOSCache:
    """Pure-NumPy Arrival-Order Speaker Cache matching NeMo SortformerModules."""

    def __init__(
        self,
        spkcache_len: int = SPKCACHE_LEN,
        fifo_len: int = FIFO_LEN,
        emb_dim: int = EMB_DIM,
        n_spk: int = N_SPK,
    ) -> None:
        self.spkcache_len = spkcache_len
        self.fifo_len = fifo_len
        self.emb_dim = emb_dim
        self.n_spk = n_spk

        self.spkcache = np.zeros((1, 0, emb_dim), dtype=np.float32)
        self.spkcache_preds: np.ndarray | None = None
        self.fifo = np.zeros((1, 0, emb_dim), dtype=np.float32)
        self.mean_sil_emb = np.zeros((emb_dim,), dtype=np.float32)
        self.n_sil_frames = 0

        budget = spkcache_len // n_spk - SPKCACHE_SIL_FRAMES_PER_SPK
        self.min_pos_scores = math.floor(budget * MIN_POS_SCORES_RATE)
        self.n_strong_boost = math.floor(budget * STRONG_BOOST_RATE)
        self.n_weak_boost = math.floor(budget * WEAK_BOOST_RATE)

    def _update_silence_profile(self, embs: np.ndarray, probs: np.ndarray) -> None:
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
        scores[self.spkcache_len :] += SCORES_BOOST_LATEST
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

        k = self.spkcache_len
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
        self._update_silence_profile(pre_embs[0, :valid, :], chunk_preds[:valid])

        prev_fifo_len = self.fifo.shape[1]
        self.fifo = np.concatenate([self.fifo, pre_embs[:, :valid, :]], axis=1)
        fifo_all_preds = np.concatenate([fifo_preds[:prev_fifo_len], chunk_preds[:valid]], axis=0)

        if self.fifo.shape[1] > self.fifo_len:
            pop = self.fifo.shape[1] - self.fifo_len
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

            if cat_embs.shape[0] > self.spkcache_len:
                cat_embs, cat_preds = self._compress(cat_embs, cat_preds)
                self.spkcache_preds = cat_preds
            else:
                self.spkcache_preds = None

            self.spkcache = cat_embs[None]


def _pad_state(
    spkcache: np.ndarray,
    fifo: np.ndarray,
    spkcache_len: int = SPKCACHE_LEN,
    fifo_len: int = FIFO_LEN,
    emb_dim: int = EMB_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    sc = np.zeros((1, spkcache_len, emb_dim), dtype=np.float32)
    if spkcache.shape[1] > 0:
        n = min(spkcache.shape[1], spkcache_len)
        sc[:, :n, :] = spkcache[:, -n:, :]
    ff = np.zeros((1, fifo_len, emb_dim), dtype=np.float32)
    if fifo.shape[1] > 0:
        n = min(fifo.shape[1], fifo_len)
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

    cold_npu = sessions["coldstart"]
    npu = sessions["npu"]
    g = sessions["geom"]
    cold_mel = g["cold_mel"]
    chunk_mel = g["chunk_mel"]
    n_mels = g["n_mels"]
    spkcache_len = g["spkcache_len"]
    fifo_len = g["fifo_len"]
    emb_dim = g["emb_dim"]
    n_spk = g["n_spk"]
    subsampling = g["subsampling"]

    cache = _SortformerAOSCache(
        spkcache_len=spkcache_len, fifo_len=fifo_len, emb_dim=emb_dim, n_spk=n_spk
    )

    # 1-shot cold-start on NPU
    cur0 = min(cold_mel, total)
    cf0 = np.zeros((1, cold_mel, n_mels), dtype=np.float32)
    cf0[0, :cur0, :] = feats[:cur0]
    valid0 = (cur0 + subsampling - 1) // subsampling

    outs0 = cold_npu.run(
        None,
        {
            "chunk": cf0,
            "chunk_lengths": np.array([cur0], dtype=np.int32),
            "spkcache": np.zeros((1, g["cold_sc_rows"], emb_dim), dtype=np.float32),
            "spkcache_lengths": np.array([0], dtype=np.int32),
            "fifo": np.zeros((1, g["cold_ff_rows"], emb_dim), dtype=np.float32),
            "fifo_lengths": np.array([0], dtype=np.int32),
        },
    )
    preds0_all = next(o for o in outs0 if o.ndim == 3 and o.shape[-1] == n_spk)[0]
    embs0 = next(o for o in outs0 if o.ndim == 3 and o.shape[-1] == emb_dim)
    prefix_rows = preds0_all.shape[0] - embs0.shape[1]
    if prefix_rows < 0:
        raise RuntimeError(
            f"Unexpected Sortformer cold-start output shapes: "
            f"preds={preds0_all.shape}, embs={embs0.shape}"
        )
    chunk_preds0 = preds0_all[prefix_rows : prefix_rows + valid0]
    cache.update(
        embs0,
        valid0,
        np.zeros((0, n_spk), dtype=np.float32),
        np.zeros((0, n_spk), dtype=np.float32),
        chunk_preds0,
    )
    all_preds: list[np.ndarray] = [chunk_preds0]

    # Steady-state chunks on NPU
    for a in range(cold_mel, total, chunk_mel):
        b = min(a + chunk_mel, total)
        cur = b - a
        cf = np.zeros((1, chunk_mel, n_mels), dtype=np.float32)
        cf[0, :cur, :] = feats[a:b]
        valid = (cur + subsampling - 1) // subsampling

        sc_pad, ff_pad = _pad_state(
            cache.spkcache, cache.fifo, spkcache_len, fifo_len, emb_dim
        )
        outs = npu.run(
            None,
            {
                "chunk": cf,
                "chunk_lengths": np.array([cur], dtype=np.int32),
                "spkcache": sc_pad,
                "spkcache_lengths": np.array([spkcache_len], dtype=np.int32),
                "fifo": ff_pad,
                "fifo_lengths": np.array([fifo_len], dtype=np.int32),
            },
        )
        preds_all = next(o for o in outs if o.ndim == 3 and o.shape[-1] == n_spk)[0]
        pre_embs = next(o for o in outs if o.ndim == 3 and o.shape[-1] == emb_dim)
        sc_preds = preds_all[:spkcache_len]
        fifo_preds = preds_all[spkcache_len : spkcache_len + fifo_len]
        chunk_preds = preds_all[spkcache_len + fifo_len :][:valid]

        cache.update(pre_embs, valid, sc_preds, fifo_preds, chunk_preds)
        all_preds.append(chunk_preds)

    probs_all = np.concatenate(all_preds, axis=0)
    speaker_ts: list[tuple[int, int, int]] = []
    active_slots: dict[int, int] = {}
    for slot in range(n_spk):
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
    """Full-NPU diarizer backend for Sortformer v2 / v2.1 (<=4 speakers)."""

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
