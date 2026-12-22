"""Audio kept as one long 16 kHz int16 file per source, plus a JSONL list of clips. Fast to read at random, no re-decoding."""
import json
from pathlib import Path

import numpy as np

from titra.media import RATE, decode  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / 'data/clips'


def workers(most=3):
    """How many processes to use. One while the Front Desk project measures speed: its models run on the processor."""
    user = ROOT.parent / 'gpu-user.txt'
    return 1 if user.exists() and user.read_text(errors='ignore').startswith('front-desk') else most


def write(name, clips):
    """clips: iterable of (int16 audio, dict). Adds start and samples to each dict."""
    CLIPS.mkdir(parents=True, exist_ok=True)
    rows, at = [], 0
    with open(CLIPS / f'{name}.pcm', 'wb') as f:
        for audio, row in clips:
            f.write(audio.tobytes())
            rows.append({**row, 'id': f'{name}-{len(rows)}', 'file': name, 'start': at, 'samples': len(audio)})
            at += len(audio)
    save(CLIPS / f'{name}.jsonl', rows)
    print(f'{name}: {len(rows)} clips, {at / RATE / 3600:.2f} h', flush=True)
    return rows


def save(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf8')


def load(name):
    path = Path(name) if str(name).endswith('.jsonl') else CLIPS / f'{name}.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


_open = {}


def audio(row):
    """float32 audio of one clip."""
    if row['file'] not in _open:
        _open[row['file']] = np.memmap(CLIPS / f'{row["file"]}.pcm', 'int16', 'r')
    return np.asarray(_open[row['file']][row['start']:row['start'] + row['samples']], 'float32') / 32768
