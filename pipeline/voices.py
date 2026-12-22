"""Voice fingerprints, used to keep the people in the test sets out of training. python -m pipeline.voices <clips> ..."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pipeline.store import CLIPS, RATE, ROOT, audio, load, workers

_net = None


def fingerprint(x):
    """Unit-length vector of the middle 6 s. Two clips of one person usually score above .5, two people below .3."""
    global _net
    import torch, torchaudio
    if _net is None:
        import onnxruntime as ort
        torch.set_num_threads(1)
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        _net = ort.InferenceSession(str(ROOT / 'models/speaker/voxceleb_resnet34_LM.onnx'), o, providers=['CPUExecutionProvider'])
    middle = len(x) // 2
    x = x[max(0, middle - 3 * RATE):middle + 3 * RATE]
    if len(x) < RATE:
        x = np.tile(x, RATE // max(1, len(x)) + 1)
    f = torchaudio.compliance.kaldi.fbank(torch.from_numpy(x[None] * 32768.), num_mel_bins=80, frame_length=25, frame_shift=10, window_type='hamming',
                                          dither=0., sample_frequency=RATE).numpy()
    v = _net.run(None, {_net.get_inputs()[0].name: (f - f.mean(0))[None].astype('float32')})[0][0]
    return v / np.linalg.norm(v)


def _one(row):
    return fingerprint(audio(row))


def voices(name, pool=None):
    path = CLIPS / f'{name}.voices.npy'
    rows = load(name)
    if path.exists() and len(v := np.load(path)) == len(rows):
        return v
    own = pool or ProcessPoolExecutor(workers())
    v = np.stack(list(own.map(_one, rows, chunksize=32))).astype('float32')
    np.save(path, v)
    print(f'{name}: {len(v)} voices', flush=True)
    return v


if __name__ == '__main__':
    with ProcessPoolExecutor(workers()) as pool:
        for name in sys.argv[1:]:
            voices(Path(name).stem, pool)
