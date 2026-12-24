"""Which language is spoken in each video, asked of plain Whisper large-v3, not of our model. python -m evals.language <set>

Writes evals/results/language-<set>.json: for each video the share of its speech windows heard as each language.
"""
import collections, json, sys

import numpy as np

from pipeline.store import RATE, ROOT, audio, load
from titra.engine import Options, Titra, speech, windows

if __name__ == '__main__':
    o = Options()
    t, out = Titra(ROOT / 'models/whisper-large-v3-ct2', options=o), {}
    for r in load(ROOT / f'data/sets/{sys.argv[1]}.jsonl'):
        x = audio(r)
        parts, heard = [p for p in windows(speech(x, o), o) if p[1] - p[0] > 3 * RATE], collections.Counter()
        for k in range(0, len(parts), 8):
            some = [x[slice(*p)] for p in parts[k:k + 8]]
            for best, wave in zip(t.model.detect_language(t.encode(some)), some):
                heard[best[0][0].strip('<|>')] += len(wave)
        total = sum(heard.values())
        out[r['id']] = {'title': r['title'], 'minutes': round(len(x) / RATE / 60, 1), 'heard': {k: round(v / total, 3) for k, v in heard.most_common(4)}}
        print(out[r['id']], flush=True)
    (ROOT / f'evals/results/language-{sys.argv[1]}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
