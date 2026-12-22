"""Adds my training to the published Whisper large-v3, straight in its CTranslate2 file, with NumPy only.

The published model is one binary file of named weights. The add-on holds two thin matrices for each trained layer; their
product is added to that layer. CTranslate2 keeps query, key and value of self-attention in one matrix, so those three
corrections go to their own rows of it. No PyTorch, no conversion tools: 3 GB in, 3 GB out, about a minute.
"""
import json
import struct
from pathlib import Path

import numpy as np

TYPES = {0: 'float32', 1: 'int8', 2: 'int16', 3: 'int32', 4: 'float16'}


def variables(path):
    """[(name, shape, type, where the numbers start, size in bytes)] of a CTranslate2 model file."""
    out = []
    with open(path, 'rb') as f:
        def number(kind):
            return struct.unpack('<' + kind, f.read(struct.calcsize(kind)))[0]

        def string():
            return f.read(number('H'))[:-1].decode()
        version = number('I')
        assert version >= 6, 'this model file is too old'
        string(), number('I')
        for _ in range(number('I')):
            name = string()
            shape = tuple(number('I') for _ in range(number('B')))
            kind, size = TYPES.get(number('B')), number('I')
            out.append((name, shape, kind, f.tell(), size))
            f.seek(size, 1)
    return out


def place(layer):
    """model.encoder.layers.3.self_attn.k_proj -> (CTranslate2 name, part of the matrix)"""
    parts = layer.removeprefix('model.').split('.')
    side, number, block = parts[0], parts[2], parts[3:]
    if block[0] in ('fc1', 'fc2'):
        return f'{side}/layer_{number}/ffn/linear_{int(block[0] == "fc2")}/weight', None
    name, what = ('self_attention' if block[0] == 'self_attn' else 'attention'), block[1]
    if name == 'self_attention':
        return f'{side}/layer_{number}/{name}/linear_{int(what == "out_proj")}/weight', {'q_proj': 0, 'k_proj': 1, 'v_proj': 2}.get(what)
    linear, part = {'q_proj': (0, None), 'k_proj': (1, 0), 'v_proj': (1, 1), 'out_proj': (2, None)}[what]
    return f'{side}/layer_{number}/{name}/linear_{linear}/weight', part


def read_addon(path):
    """A safetensors file, read by hand: a JSON header, then the numbers."""
    data = np.memmap(path, 'uint8', 'r')
    size = int(data[:8].view('<u8')[0])
    head = json.loads(bytes(data[8:8 + size]))
    out = {}
    for name, info in head.items():
        if name != '__metadata__':
            a, b = info['data_offsets']
            out[name] = np.frombuffer(data[8 + size + a:8 + size + b], {'F16': 'float16', 'F32': 'float32'}[info['dtype']]).reshape(info['shape'])
    return out


def add(model, addon, progress=None):
    """Changes the weights in the file `model`. Work on a copy: doing it twice would add the training twice."""
    lora = read_addon(addon) if isinstance(addon, (str, Path)) else addon
    where = {name: rest for name, *rest in variables(model)}
    layers = sorted(k[:-2] for k in lora if k.endswith('.A'))
    with open(model, 'r+b') as f:
        for i, layer in enumerate(layers):
            name, part = place(layer)
            shape, kind, at, size = where[name]
            change = lora[layer + '.B'].astype('float32') @ lora[layer + '.A'].astype('float32')
            f.seek(at)
            w = np.frombuffer(f.read(size), kind).reshape(shape).astype('float32')
            rows = slice(None) if part is None else slice(part * change.shape[0], (part + 1) * change.shape[0])
            w[rows] += change
            f.seek(at)
            f.write(w.astype(kind).tobytes())
            if progress:
                progress((i + 1) / len(layers))
    return len(layers)
