"""LoRA for Whisper, written out: each chosen linear layer keeps its frozen 16-bit weights and learns a small correction B(A(x)).

Only A and B are trained and saved, about 1 to 2% of the model. merge() folds them back into the original weights.
"""
import torch
from torch import nn

ALL = ('q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2')


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base, self.scale, self.drop = base, alpha / rank, dropout
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=5 ** .5)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        y = nn.functional.dropout(x, self.drop, self.training).to(x.dtype)
        return self.base(x) + ((y @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype)) * self.scale


def add_lora(model, rank=32, alpha=32, dropout=.05, names=ALL):
    model.requires_grad_(False)
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.rsplit('.', 1)[-1] in names:
            parent = model.get_submodule(name.rsplit('.', 1)[0])
            setattr(parent, name.rsplit('.', 1)[-1], LoRA(module, rank, alpha, dropout))
    return model


def lora_state(model):
    return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k.endswith(('.A', '.B'))}


def merge(state, tensors, scale=1.):
    """Adds the corrections in `state` to a dict of plain weights, in place."""
    for key in [k for k in state if k.endswith('.A')]:
        layer = key[:-2]
        w = tensors[layer + '.weight']
        delta = state[layer + '.B'].float() @ state[key].float() * scale
        tensors[layer + '.weight'] = (w.float() + delta.to(w.device)).to(w.dtype)
    return tensors
