"""All final numbers in one place, for every model that has finished. python -m evals.report

Videos are counted twice: all ten as planned, and those where more than half of the speech is heard as Albanian (evals/language.py).
"""
import json, random

from evals.video import compare, summary, unsure
from pipeline.store import RATE, ROOT, load

OURS, BEST = 'titra-sq', 'flutra-turbo-sq-ct2'


def spoken(name):
    """The ids of the videos that are spoken in Albanian."""
    heard = json.loads((ROOT / f'evals/results/language-{name}.json').read_text(encoding='utf8'))
    return [i for i, v in heard.items() if v['heard'].get('sq', 0) > .5]


def videos(name='test-video'):
    rows, keep, table = {r['id']: r for r in load(ROOT / f'data/sets/{name}.jsonl')}, spoken(name), {}
    for f in sorted((ROOT / f'runs/video/{name}').glob('*.json')):
        saved = json.loads(f.read_text(encoding='utf8'))
        if set(saved) != set(rows):
            print('not complete:', f.stem)
            continue
        got = {i: compare(r, saved[i]['words']) for i, r in rows.items()}
        size = {i: r['samples'] / RATE for i, r in rows.items()}
        part = lambda ids: summary([got[i] for i in ids]) | {'videos': len(ids), 'minutes': round(sum(size[i] for i in ids) / 60, 1)}
        table[f.stem] = {'all': part(list(rows)), 'spoken Albanian': part(keep) | {'unsure under 0.7': unsure([got[i] for i in keep], (.7,))[.7]},
                         'each': {rows[i]['title']: summary([got[i]])['wer'] for i in keep}}
    return table


def gap(name='test-video'):
    """Titra against the best existing model on the very same minutes: how many points fewer words are wrong, with a 95% range."""
    rows, keep, cells = {r['id']: r for r in load(ROOT / f'data/sets/{name}.jsonl')}, spoken(name), []
    a, b = (json.loads((ROOT / f'runs/video/{name}/{m}.json').read_text(encoding='utf8')) for m in (OURS, BEST))
    for i in keep:
        cells += [(x[0] - y[0], x[1]) for x, y in zip(compare(rows[i], b[i]['words'])['minutes'], compare(rows[i], a[i]['words'])['minutes'], strict=True)]
    rate, rnd = lambda c: sum(x[0] for x in c) / sum(x[1] for x in c), random.Random(0)
    again = sorted(rate(rnd.choices(cells, k=len(cells))) for _ in range(1000))
    return {'fewer wrong, points': round(rate(cells) * 100, 1), 'range': [round(again[25] * 100, 1), round(again[974] * 100, 1)]}


if __name__ == '__main__':
    out = videos()
    print('Titra against Flutra:', gap())
    (ROOT / 'evals/results/test-video-report.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    for m, t in out.items():
        a, b = t['all'], t['spoken Albanian']
        print(f"{m:28} all {a['wer']:.1%} ({a['range'][0]:.1%}-{a['range'][1]:.1%})  Albanian {b['wer']:.1%} ({b['range'][0]:.1%}-{b['range'][1]:.1%}) CER {b['cer']:.1%}"
              f" loose {b['wer without ë ç']:.1%} within .3 s {b['starts within 0.3 s']:.0%}", {k[:12]: round(v, 3) for k, v in t['each'].items()}, b['unsure under 0.7'])
