"""MSDD speaker-pair decoder run on the CPU from NVIDIA's original checkpoint.

The MSDD decoder of the speaker-identification path (NeMo
`diar_msdd_telephonic`) comes with no license to redistribute a compiled
derivative, so this app does what upstream Buzz's NeMo path does: the user's
own machine fetches NVIDIA's unmodified `.nemo` archive from NGC, and only the
decoder weights are read out of it. The segmentation and TitaNet stages around
the decoder stay on the NPU (buzz.transcriber.speaker_diarization_npu).

The network below follows the inference-time forward pass of NeMo's
`MSDD_module` (NeMo toolkit, Apache-2.0):

  ms_emb_seq (B,T,5,192) + ms_avg_embs (B,5,192,2) ->
  conv_scale_weights (cat avg+seq -> per-scale CNN(15,1) -> 16ch + BN +
  leaky -> conv_to_linear 3072->256 -> softmax(5)) ->
  context = cosine_sim(seq, avg) * weights -> view(B,T,10) -> dist_to_emb
  10->256 -> LSTM(256, 2 layers, bidir) -> hidden_to_spks(512->2) -> sigmoid

This module imports torch at import time, so its consumer imports it lazily.
"""

import contextlib
import io
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE_N = 5
NUM_SPKS = 2
HIDDEN = 256
EMB_DIM = 192
SEQ_T = 50            # diar_window_length: base frames per decoder window
BATCH = 64            # decoder windows per forward pass
# The decoder runs on a fraction of the machine's cores on purpose. Its LSTM
# takes the same wall time at every thread count (it does not parallelize), so
# threads beyond two only spin. One batch of 64 windows on an 18-core
# Snapdragon X2 Elite measured wall / CPU: 0.44 s / 0.44 s at one thread,
# 0.34 / 0.66 at two, 0.29 / 1.14 at four, 0.55 / 9.66 at the default of 18.
# The cap also keeps torch from spinning up a thread pool it would not use.
THREADS = 2


@contextlib.contextmanager
def _thread_cap():
    """Run on at most THREADS torch threads, then restore the process's own
    thread count for the rest of the app's torch work."""
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, THREADS))
    try:
        yield
    finally:
        torch.set_num_threads(threads)


class MsddDecoder(nn.Module):
    """The MSDD decoder network. Dropout is identity in eval mode, exactly
    like the vendor's inference path."""

    def __init__(self):
        super().__init__()
        self.scale_n = SCALE_N
        self.num_spks = NUM_SPKS
        self.emb_dim = EMB_DIM
        self.cnn_output_ch = 16
        self.conv_repeat = 1
        self.eps = 1e-6
        self.softmax = nn.Softmax(dim=2)
        self.cos_dist = nn.CosineSimilarity(dim=3, eps=self.eps)
        self.lstm = nn.LSTM(HIDDEN, HIDDEN, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.5)
        self.conv = nn.ModuleList([
            nn.Sequential(nn.Conv2d(1, 16, kernel_size=(SCALE_N + SCALE_N * NUM_SPKS, 1)),
                          nn.ReLU(),
                          nn.BatchNorm2d(16, eps=0.001, momentum=0.99)),
            nn.Sequential(nn.Conv2d(1, 16, kernel_size=(16, 1)), nn.ReLU(),
                          nn.BatchNorm2d(16, eps=0.001, momentum=0.99)),
        ])
        self.conv_bn = nn.ModuleList([nn.BatchNorm2d(EMB_DIM, affine=False),
                                      nn.BatchNorm2d(EMB_DIM, affine=False)])
        self.conv_to_linear = nn.Linear(EMB_DIM * 16, HIDDEN)
        self.linear_to_weights = nn.Linear(HIDDEN, SCALE_N)
        self.hidden_to_spks = nn.Linear(2 * HIDDEN, NUM_SPKS)
        self.dist_to_emb = nn.Linear(SCALE_N * NUM_SPKS, HIDDEN)
        self.dropout = nn.Dropout(0.5)

    @classmethod
    def load(cls, nemo_path: Path) -> "MsddDecoder":
        """Build the decoder from the weights inside NVIDIA's `.nemo` archive
        (a gzipped tar holding `model_weights.ckpt`). Only the `msdd.*`
        tensors are loaded; the embedded speaker-model copy is not, since the
        compiled TitaNet context provides the embeddings."""
        with _thread_cap():
            return cls._load(nemo_path)

    @classmethod
    def _load(cls, nemo_path: Path) -> "MsddDecoder":
        try:
            with tarfile.open(nemo_path, "r:*") as archive:
                member = archive.extractfile("model_weights.ckpt")
                if member is None:
                    raise RuntimeError("no model_weights.ckpt member")
                state = torch.load(io.BytesIO(member.read()), map_location="cpu",
                                   weights_only=True)
        except Exception as e:
            raise RuntimeError(
                f"{nemo_path} is not a readable diar_msdd_telephonic "
                f"checkpoint: {e}") from e

        weights = {k[len("msdd."):]: v for k, v in state.items()
                   if k.startswith("msdd.")}
        # checkpoint keys carry the ConvLayer wrapper: conv.{i}.cnn.{j} -> conv.{i}.{j}
        weights = {k.replace(".cnn.", "."): v for k, v in weights.items()}

        model = cls()
        missing, unexpected = model.load_state_dict(weights, strict=False)
        unexpected = [u for u in unexpected if not u.startswith("_speaker_model.")]
        missing = [m for m in missing if "dropout" not in m]
        if missing or unexpected:
            raise RuntimeError(
                f"{nemo_path} does not match the MSDD decoder architecture: "
                f"missing weights {missing}, unexpected weights {unexpected}")
        return model.eval().requires_grad_(False)

    def conv_forward(self, conv_input, conv_module, bn_module, first_layer=False):
        conv_out = conv_module(conv_input)
        conv_out = conv_out.permute(0, 2, 1, 3) if not first_layer else conv_out
        conv_out = conv_out.reshape(self.B, self.T, self.cnn_output_ch, self.emb_dim)
        conv_out = conv_out.unsqueeze(2).flatten(0, 1)
        conv_out = bn_module(conv_out.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        conv_out = self.dropout(F.leaky_relu(conv_out))
        return conv_out

    def conv_scale_weights(self, ms_avg_embs_perm, ms_emb_seq_single):
        B, T = self.B, self.T
        ms_cnn_input_seq = torch.cat([ms_avg_embs_perm, ms_emb_seq_single], dim=2)
        ms_cnn_input_seq = ms_cnn_input_seq.unsqueeze(2).flatten(0, 1)
        conv_out = self.conv_forward(ms_cnn_input_seq, self.conv[0], self.conv_bn[0], True)
        for idx in range(1, self.conv_repeat + 1):
            conv_out = self.conv_forward(conv_out, self.conv[idx], self.conv_bn[idx], False)
        lin = conv_out.reshape(B, T, self.cnn_output_ch * self.emb_dim)
        hidden = self.dropout(F.leaky_relu(self.conv_to_linear(lin)))
        w = self.softmax(self.linear_to_weights(hidden))
        return w.unsqueeze(3).expand(-1, -1, -1, self.num_spks)

    def forward(self, ms_emb_seq, ms_avg_embs):
        B, T = ms_emb_seq.shape[0], ms_emb_seq.shape[1]
        self.B, self.T = B, T
        _ms_emb_seq = ms_emb_seq.unsqueeze(4).expand(-1, -1, -1, -1, self.num_spks)
        avg = ms_avg_embs.unsqueeze(1).expand(-1, T, -1, -1, -1)
        avg_perm = avg.permute(0, 1, 2, 4, 3).reshape(B, T, -1, self.emb_dim)
        w = self.conv_scale_weights(avg_perm, ms_emb_seq)
        cos_seq = self.cos_dist(_ms_emb_seq, avg)
        context = (w * cos_seq).reshape(B, T, -1)
        context = self.dropout(F.relu(self.dist_to_emb(context)))
        lstm_out = self.lstm(context)[0]
        hidden = self.dropout(F.relu(lstm_out))
        preds = torch.sigmoid(self.hidden_to_spks(hidden))
        return preds, w

    def predict(self, ms_emb_seq: np.ndarray, ms_avg_embs: np.ndarray) -> np.ndarray:
        """Per-frame two-speaker probabilities for a batch of decoder windows.

        ms_emb_seq: (B, SEQ_T, 5, 192) multiscale speaker embeddings of each
        window; ms_avg_embs: (B, 5, 192, 2) the pair's average embeddings.
        Returns (B, SEQ_T, 2) float32. Inputs are evaluated BATCH windows at
        a time, so a long recording never stacks all of them at once."""
        n = len(ms_emb_seq)
        out = np.empty((n, SEQ_T, NUM_SPKS), np.float32)
        with _thread_cap(), torch.inference_mode():
            for i in range(0, n, BATCH):
                preds, _ = self(torch.from_numpy(np.ascontiguousarray(ms_emb_seq[i:i + BATCH])),
                                torch.from_numpy(np.ascontiguousarray(ms_avg_embs[i:i + BATCH])))
                out[i:i + BATCH] = preds.numpy()
        return out
