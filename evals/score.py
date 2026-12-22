"""Word and character error rates with ranges, and where the errors are. python -m evals.score <clips> [model ...]"""
import collections, json, random, re, sys
from pathlib import Path

from pipeline.store import ROOT, load
from titra.text import align, clean, distance, loose, normalise


def rate(rows):
    n = sum(r[1] for r in rows)
    return sum(r[0] for r in rows) / max(1, n)


def spread(rows, groups, times=1000):
    """95% range from resampling whole speakers, sessions or videos, not single clips."""
    by = collections.defaultdict(lambda: [0, 0])
    for r, g in zip(rows, groups):
        by[g][0] += r[0]
        by[g][1] += r[1]
    pool, rnd = list(by.values()), random.Random(0)
    got = sorted(rate(rnd.choices(pool, k=len(pool))) for _ in range(times))
    return got[int(.025 * times)], got[int(.975 * times)]


def is_name(word, first):
    return not first and word[:1].isupper() and len(word) > 2


def breakdown(refs, hyps):
    """Which words go wrong: plain, with ë or ç, names (capital letter inside a sentence) and numbers."""
    seen, wrong, folded = collections.Counter(), collections.Counter(), 0
    for ref, hyp in zip(refs, hyps):
        names, first = set(), True
        for w in clean(ref).split():
            if is_name(w.strip('"\'(),.;:!?-'), first):
                names |= set(normalise(w).split())
            first = w[-1:] in '.!?:"'
        numbers = {w for t in re.findall(r'\d[\d.,]*', clean(ref)) for w in normalise(t).split()} - {'e'}
        for op, r, h in align(normalise(ref).split(), normalise(hyp).split()):
            if r is None:
                wrong['extra words'] += 1
                continue
            kinds = ['all'] + (['name'] if r in names else []) + (['number'] if r in numbers else []) + (['has ë or ç'] if set(r) & set('ëç') else [])
            for k in kinds:
                seen[k] += 1
                wrong[k] += op != '='
            folded += op == 's' and loose(r) == loose(h)
    n = max(1, seen['all'])
    return {'words': seen['all'], **{f'wrong: {k}': round(wrong[k] / seen[k], 4) for k in seen}, 'extra words': round(wrong['extra words'] / n, 4),
            'only ë, ç or apostrophe wrong': round(folded / n, 4)}


def score(refs, hyps, groups):
    words = [(distance(r, h), len(r)) for r, h in ((normalise(a).split(), normalise(b).split()) for a, b in zip(refs, hyps))]
    chars = [(distance(r, h), len(r)) for r, h in ((normalise(a), normalise(b)) for a, b in zip(refs, hyps))]
    soft = [(distance(r, h), len(r)) for r, h in ((loose(a).split(), loose(b).split()) for a, b in zip(refs, hyps))]
    low, high = spread(words, groups)
    return {'wer': round(rate(words), 4), 'range': [round(low, 4), round(high, 4)], 'cer': round(rate(chars), 4), 'wer without ë ç': round(rate(soft), 4), 'clips': len(refs)}


if __name__ == '__main__':
    clips = sys.argv[1]
    rows, folder = load(clips), ROOT / 'runs/out' / Path(clips).stem
    table = {}
    for f in sorted(folder.glob('*.jsonl')):
        if sys.argv[2:] and f.stem not in sys.argv[2:]:
            continue
        got = {r['id']: r['hyp'] for r in load(f)}
        part = [r for r in rows if r['id'] in got]
        refs, hyps = [r['text'] for r in part], [got[r['id']] for r in part]
        s = score(refs, hyps, [r['group'] for r in part])
        table[f.stem] = {**s, **breakdown(refs, hyps)}
        print(f"{f.stem:34} WER {s['wer']:.1%} ({s['range'][0]:.1%} to {s['range'][1]:.1%})  CER {s['cer']:.1%}  loose {s['wer without ë ç']:.1%}  n={len(part)}", flush=True)
    (ROOT / 'evals/results').mkdir(exist_ok=True)
    (ROOT / f'evals/results/{Path(clips).stem}.json').write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding='utf8')
