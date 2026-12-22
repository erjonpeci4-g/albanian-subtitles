"""Transcribes a list of clips with one model and saves the raw output. Nothing is scored here.

python -m evals.transcribe <model folder> <clips name or .jsonl> [--compute float16] [--batch 16] [--beam 1]
Clips up to 30 s are read in batches. Output: runs/out/<clips>/<model>[-compute].jsonl
"""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pipeline.store import RATE, ROOT, audio, load, save


def transcriber(folder, compute='float16', device='cuda'):
    import ctranslate2, tokenizers
    from faster_whisper.feature_extractor import FeatureExtractor
    from titra.gpu import prepare
    prepare()
    folder = Path(folder)
    model = ctranslate2.models.Whisper(str(folder), device=device, compute_type=compute)
    tok = tokenizers.Tokenizer.from_file(str(folder / 'tokenizer.json'))
    features = FeatureExtractor(feature_size=model.n_mels)
    start = [tok.token_to_id(t) for t in ('<|startoftranscript|>', '<|sq|>', '<|transcribe|>', '<|notimestamps|>')]

    def mel(x):
        x = np.pad(x[:RATE * 30], (0, max(0, RATE * 30 - len(x))))
        return features(x, padding=0)[:, :3000].astype('float32')

    def run(waves, beam=1):
        """[(text, average log probability per token)] for a batch of clips."""
        with ThreadPoolExecutor(6) as pool:
            batch = np.ascontiguousarray(np.stack(list(pool.map(mel, waves))))
        out = model.generate(ctranslate2.StorageView.from_array(batch), [start] * len(waves), beam_size=beam, return_scores=True,
                             max_length=448, repetition_penalty=1, no_repeat_ngram_size=0)
        end = tok.token_to_id('<|endoftext|>')
        return [(tok.decode([t for t in o.sequences_ids[0] if t < end]).strip(), float(o.scores[0])) for o in out]
    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model'), p.add_argument('clips')
    p.add_argument('--compute', default='float16'), p.add_argument('--batch', type=int, default=16)
    p.add_argument('--beam', type=int, default=1), p.add_argument('--limit', type=int)
    a = p.parse_args()
    rows = load(a.clips)[:a.limit]
    name = Path(a.model).name + ('' if a.compute == 'float16' else '-' + a.compute) + ('' if a.beam == 1 else f'-beam{a.beam}')
    out = ROOT / 'runs/out' / Path(a.clips).stem / f'{name}.jsonl'
    if out.exists() and len(load(out)) == len(rows):
        return print(out, 'already done')
    run = transcriber(ROOT / 'models' / a.model, a.compute)
    order = sorted(range(len(rows)), key=lambda i: -rows[i]['samples'])
    results, began = {}, time.time()
    for k in range(0, len(order), a.batch):
        part = order[k:k + a.batch]
        for i, (text, score) in zip(part, run([audio(rows[i]) for i in part], a.beam)):
            results[i] = {'id': rows[i]['id'], 'hyp': text, 'score': round(score, 4)}
    took = time.time() - began
    save(out, [results[i] for i in range(len(rows))])
    hours = sum(r['samples'] for r in rows) / RATE / 3600
    print(f'{out}: {len(rows)} clips, {hours:.2f} h in {took:.0f} s, {hours * 3600 / took:.0f}x real time', flush=True)


if __name__ == '__main__':
    main()
