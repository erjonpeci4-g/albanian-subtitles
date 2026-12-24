"""Whole videos, exactly as the app does it, against subtitles written by people.

python -m evals.video <model folder> <set, such as test-video> [--compute int8_float16] [--batch 8] [--redo]
Saves every word to runs/video/<set>/<model>.json and prints: word error rate, start times, speed, and whether unsure words are wrong.
"""
import argparse, json, random, time
from pathlib import Path

import numpy as np

from pipeline.store import RATE, ROOT, audio, load
from titra.engine import Options, Titra
from titra.text import align_long, distance, loose, normalise


def flat(items):
    """[(normalised word, position of the item it came from)]"""
    return [(w, i) for i, text in enumerate(items) for w in normalise(text).split()]


def compare(row, words):
    """One video. The reference covers only what the uploader wrote, so words outside its first and last subtitle are ignored."""
    segments = [s for s in row['segments'] if normalise(s[2])]
    first, last = segments[0][0] - 1, segments[-1][1] + 1
    words = [w for w in words if first <= (w['start'] + w['end']) / 2 <= last]
    ref, hyp = flat([s[2] for s in segments]), flat([w['text'] for w in words])
    path = align_long([w for w, _ in ref], [w for w, _ in hyp])
    minutes, starts, marks, lead = {}, [], [], {}
    for k, (_, i) in enumerate(ref):
        lead.setdefault(i, k)
    now = segments[0][0]
    for op, i, j in path:
        if i is not None:
            now = segments[ref[i][1]][0]
        cell = minutes.setdefault(int(now // 60), [0, 0])
        cell[0] += op != '='
        cell[1] += i is not None
        if op == '=' and lead[ref[i][1]] == i:
            starts.append(words[hyp[j][1]]['start'] - segments[ref[i][1]][0])
        if j is not None:
            marks.append((words[hyp[j][1]]['sure'], op == '='))
    soft = distance(loose(' '.join(s[2] for s in segments)).split(), loose(' '.join(w['text'] for w in words)).split())
    a, b = ' '.join(w for w, _ in ref), ' '.join(w for w, _ in hyp)
    return {'minutes': list(minutes.values()), 'starts': starts, 'marks': marks, 'soft': soft, 'letters': [distance(a, b), len(a)]}


def summary(results):
    cells = [c for r in results for c in r['minutes']]
    rate = lambda c: sum(x[0] for x in c) / max(1, sum(x[1] for x in c))
    rnd = random.Random(0)
    again = sorted(rate(rnd.choices(cells, k=len(cells))) for _ in range(1000))
    off = np.abs([s for r in results for s in r['starts']] or [0])
    n = sum(c[1] for c in cells)
    return {'wer': round(rate(cells), 4), 'range': [round(again[25], 4), round(again[974], 4)], 'words': n,
            'wer without ë ç': round(sum(r['soft'] for r in results) / n, 4),
            'cer': round(sum(r['letters'][0] for r in results) / sum(r['letters'][1] for r in results), 4),
            'start off by, middle': round(float(np.median(off)), 2), 'starts within 0.3 s': round(float(np.mean(off < .3)), 3), 'starts within 0.5 s': round(float(np.mean(off < .5)), 3)}


def unsure(results, levels=(.3, .4, .5, .6, .7, .8)):
    marks = [m for r in results for m in r['marks']]
    wrong = sum(not ok for _, ok in marks)
    out = {}
    for level in levels:
        chosen = [ok for sure, ok in marks if sure < level]
        out[level] = {'marked': round(len(chosen) / len(marks), 3), 'marked and wrong': round(sum(not ok for ok in chosen) / max(1, len(chosen)), 3),
                      'wrong words that are marked': round(sum(not ok for ok in chosen) / max(1, wrong), 3)}
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model'), p.add_argument('set')
    p.add_argument('--compute', default='int8_float16'), p.add_argument('--batch', type=int, default=8)
    p.add_argument('--beam', type=int, default=2), p.add_argument('--device', default='cuda'), p.add_argument('--redo', action='store_true')
    p.add_argument('--tag', default=''), p.add_argument('--no-snap', action='store_true')
    a = p.parse_args()
    rows = load(ROOT / f'data/sets/{a.set}.jsonl')
    path = ROOT / f'runs/video/{a.set}/{a.model}{a.tag}.json'
    if path.exists() and not a.redo:
        saved = json.loads(path.read_text(encoding='utf8'))
    else:
        titra = Titra(ROOT / 'models' / a.model, a.device, a.compute, Options(batch=a.batch, beam=a.beam, snap=not a.no_snap))
        titra.transcribe(audio(rows[0])[:60 * RATE])  # warm up
        saved = {}
        for r in rows:
            began = time.perf_counter()
            words = titra.transcribe(audio(r))
            saved[r['id']] = {'took': round(time.perf_counter() - began, 2), 'words': [w.dict() for w in words]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, ensure_ascii=False), encoding='utf8')
    results = []
    for r in rows:
        results.append(compare(r, saved[r['id']]['words']))
        s = summary(results[-1:])
        print(f"  {r.get('title', r['id'])[:40]:40} {r['samples'] / RATE / 60:5.1f} min  WER {s['wer']:.1%}  words {s['words']}", flush=True)
    total = summary(results)
    seconds, took = sum(r['samples'] for r in rows) / RATE, sum(saved[r['id']]['took'] for r in rows)
    total |= {'minutes': round(seconds / 60, 1), 'seconds needed': round(took, 1), 'times real time': round(seconds / took, 1), 'unsure': unsure(results)}
    print(a.model + a.tag, json.dumps(total, ensure_ascii=False), flush=True)
    out = ROOT / f'evals/results/{a.set}.json'
    table = json.loads(out.read_text(encoding='utf8')) if out.exists() else {}
    table[a.model + a.tag] = total
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding='utf8')
