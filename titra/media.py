"""Sound out of any video or audio file, as 16 kHz mono."""
import numpy as np

RATE = 16000


def decode(source):
    """Path or file-like object to int16 samples."""
    import av
    chunks = []
    with av.open(source) as box:
        if not box.streams.audio:
            raise ValueError('no sound')
        resampler = av.AudioResampler(format='s16', layout='mono', rate=RATE)
        for frame in box.decode(box.streams.audio[0]):
            chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return (np.concatenate(chunks) if chunks else np.zeros(0, 'int16')).astype('int16')
