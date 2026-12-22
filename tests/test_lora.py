"""The trained add-on must give the same answers in all three places: training model, merged weights, CTranslate2 file."""
import struct

import numpy as np
import pytest

torch = pytest.importorskip('torch')
torch.set_num_threads(2)  # quicker than all of them for a model this small
from safetensors.torch import save_file  # noqa: E402
from transformers import WhisperConfig, WhisperForConditionalGeneration  # noqa: E402

from titra.addon import add, place, read_addon, variables  # noqa: E402
from train.model import add_lora, lora_state, merge  # noqa: E402

SMALL = WhisperConfig(d_model=64, encoder_layers=2, decoder_layers=2, encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=128,
                      decoder_ffn_dim=128, vocab_size=100, num_mel_bins=128, pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)


def trained():
    torch.manual_seed(0)
    model = WhisperForConditionalGeneration(SMALL).eval()
    plain = {k: v.clone() for k, v in model.state_dict().items()}
    add_lora(model, 4, 4, 0.).eval()
    for name, p in model.named_parameters():
        if name.endswith('.B'):
            torch.nn.init.normal_(p, std=.02)
    return model, plain


def test_merged_model_gives_the_same_answers():
    model, plain = trained()
    x, d = torch.randn(1, 128, 3000), torch.tensor([[1, 5, 6]])
    want = model(input_features=x, decoder_input_ids=d).logits
    other = WhisperForConditionalGeneration(SMALL).eval()
    other.load_state_dict(merge(lora_state(model), plain))
    assert (want - other(input_features=x, decoder_input_ids=d).logits).abs().max() < 1e-5


def write_ct2(path, weights):
    """The same file layout CTranslate2 writes, with the self-attention query, key and value in one matrix."""
    with open(path, 'wb') as f:
        text = lambda s: f.write(struct.pack('<H', len(s) + 1) + s.encode() + b'\0')
        f.write(struct.pack('<I', 6)), text('WhisperSpec'), f.write(struct.pack('<II', 3, len(weights)))
        for name, w in weights.items():
            text(name)
            f.write(struct.pack('<B', w.ndim) + struct.pack(f'<{w.ndim}I', *w.shape) + struct.pack('<BI', 0, w.nbytes) + w.tobytes())


def test_add_on_goes_to_the_right_place(tmp_path):
    model, plain = trained()
    state = lora_state(model)
    layers = [k[:-2] for k in state if k.endswith('.A')]

    def fused(weights):
        groups = {}
        for layer in layers:
            name, part = place(layer)
            groups.setdefault(name, []).append((part or 0, weights[layer + '.weight'].float().numpy()))
        return {n: np.concatenate([w for _, w in sorted(g, key=lambda x: x[0])]) for n, g in groups.items()}
    write_ct2(tmp_path / 'model.bin', fused(plain))
    want = fused(merge(state, {k: v.clone() for k, v in plain.items()}))
    save_file(state, tmp_path / 'addon.safetensors')
    assert set(read_addon(tmp_path / 'addon.safetensors')) == set(state)
    assert add(tmp_path / 'model.bin', tmp_path / 'addon.safetensors') == len(layers)
    data = (tmp_path / 'model.bin').read_bytes()
    for name, shape, kind, at, size in variables(tmp_path / 'model.bin'):
        assert np.allclose(np.frombuffer(data[at:at + size], kind).reshape(shape), want[name], atol=1e-6), name
