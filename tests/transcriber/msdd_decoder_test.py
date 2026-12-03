import io
import tarfile

import numpy as np
import pytest
import torch

from buzz.transcriber.msdd_decoder import (
    BATCH,
    EMB_DIM,
    NUM_SPKS,
    SCALE_N,
    SEQ_T,
    MsddDecoder,
)


def _reference_decoder() -> MsddDecoder:
    """A randomly initialised decoder standing in for NVIDIA's weights."""
    torch.manual_seed(0)
    return MsddDecoder().eval().requires_grad_(False)


def _checkpoint_state(decoder: MsddDecoder) -> dict:
    """The decoder's weights under the names the checkpoint uses."""
    state = {}
    for key, value in decoder.state_dict().items():
        parts = key.split(".")
        if parts[0] == "conv":
            parts.insert(2, "cnn")
        state["msdd." + ".".join(parts)] = value
    # the checkpoint also carries a speaker-embedding model, which is not used
    state["msdd._speaker_model.encoder.weight"] = torch.zeros(1)
    return state


def _write_nemo(path, members: dict) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def _write_checkpoint_nemo(path, state) -> None:
    buffer = io.BytesIO()
    torch.save(state, buffer)
    _write_nemo(path, {"model_config.yaml": b"dummy: true\n",
                       "model_weights.ckpt": buffer.getvalue()})


def _inputs(rng, count):
    seq = rng.standard_normal((count, SEQ_T, SCALE_N, EMB_DIM)).astype(np.float32)
    avg = rng.standard_normal((count, SCALE_N, EMB_DIM, NUM_SPKS)).astype(np.float32)
    return seq, avg


def test_load_reads_the_decoder_weights_from_the_nemo_archive(tmp_path):
    reference = _reference_decoder()
    nemo = tmp_path / "diar_msdd_telephonic.nemo"
    _write_checkpoint_nemo(nemo, _checkpoint_state(reference))
    threads = torch.get_num_threads()

    loaded = MsddDecoder.load(nemo)

    assert torch.get_num_threads() == threads
    assert not loaded.training
    assert all(not parameter.requires_grad for parameter in loaded.parameters())
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)

    seq, avg = _inputs(np.random.default_rng(1), 3)
    with torch.inference_mode():
        expected, _ = reference(torch.from_numpy(seq), torch.from_numpy(avg))
    np.testing.assert_allclose(loaded.predict(seq, avg), expected.numpy(),
                               rtol=1e-5, atol=1e-6)


def test_predict_matches_single_windows_across_batches():
    decoder = _reference_decoder()
    seq, avg = _inputs(np.random.default_rng(2), 2 * BATCH + 3)

    batched = decoder.predict(seq, avg)

    assert batched.shape == (len(seq), SEQ_T, NUM_SPKS)
    assert batched.dtype == np.float32
    for i in range(len(seq)):
        single = decoder.predict(seq[i:i + 1], avg[i:i + 1])[0]
        np.testing.assert_allclose(batched[i], single, rtol=1e-5, atol=1e-6)


def test_predict_leaves_the_torch_thread_count_as_it_found_it():
    decoder = _reference_decoder()
    before = torch.get_num_threads()

    decoder.predict(*_inputs(np.random.default_rng(3), 2))

    assert torch.get_num_threads() == before


@pytest.mark.parametrize(
    "members",
    [
        None,  # not an archive at all
        {"model_config.yaml": b"dummy: true\n"},  # no weights member
    ],
)
def test_load_rejects_a_file_that_is_not_the_checkpoint(tmp_path, members):
    path = tmp_path / "bad.nemo"
    if members is None:
        path.write_bytes(b"not a tarball")
    else:
        _write_nemo(path, members)

    with pytest.raises(RuntimeError, match="not a readable"):
        MsddDecoder.load(path)


def test_load_rejects_weights_that_do_not_match_the_decoder(tmp_path):
    state = _checkpoint_state(_reference_decoder())
    del state["msdd.hidden_to_spks.weight"]
    nemo = tmp_path / "mismatch.nemo"
    _write_checkpoint_nemo(nemo, state)

    with pytest.raises(RuntimeError, match="missing weights"):
        MsddDecoder.load(nemo)
