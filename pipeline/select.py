"""Chooses development, test and training clips, and says why every other clip was left out.

python -m pipeline.select videos     whole videos for development and testing
python -m pipeline.select tests      fixes the development and test sets (done once, before any training)
python -m pipeline.select train      cleans, filters and packs the training set, away from those sets

Kept apart: whole sittings, whole videos, and voices. A training clip whose voice is close to one in a test set is dropped,
and so is one that shares a run of 8 words with a test text.
"""
import collections, hashlib, json, random, re, sys

import numpy as np

from pipeline.store import CLIPS, RATE, ROOT, audio, load, save
from pipeline.voices import fingerprint, voices
from titra.text import distance, normalise

SETS = ROOT / 'data/sets'
SAME_VOICE = .45     # voices closer than this count as the same person (95% of pairs of different people score lower)
WORST_CER = .30      # parliament text against the machine transcript that came with it: above this it is badly aligned or heavily edited
AGREE = .30          # the same against our second model, for everything that is trained on
RUN = 8
MINUTES = {'test': 45, 'dev': 12}  # per parliament
SERBIAN = set('je se da na su od za ne sam nije biti koji ovo ima ali kao ili bi što šta smo sada gospodine kosova vlada poslanik'.split())
ALBANIAN = set('të e i në që dhe për me është një nga se ka nuk do si kjo ky më ne ju po u janë edhe'.split())


def is_albanian(text):
    words = normalise(text).split()
    sq, sr = sum(w in ALBANIAN for w in words), sum(w in SERBIAN for w in words)
    return len(words) >= 3 and sq >= .12 * len(words) and sq > sr


def parliament():
    rows = []
    for name in ('sq_al', 'sq_xk'):
        for part in ('train', 'test'):
            if (CLIPS / f'{name}-{part}.jsonl').exists():
                got = load(f'{name}-{part}')
                for i, r in enumerate(got):
                    r['row'], r['pool'] = i, f'{name}-{part}'
                rows += got
    return rows


def why_not(r):
    """The first reason to leave a clip out, or None."""
    seconds, text = r['samples'] / RATE, normalise(r['text'])
    if not 1 <= seconds <= 29:
        return 'too short or too long'
    if not is_albanian(r['text']):
        return 'not Albanian'
    if not 5 <= len(text) / seconds <= 24:
        return 'too much or too little text for its length'
    if r.get('cer', 0) > WORST_CER:
        return 'text does not match the sound'
    if len(re.findall(r'\b(\w+)(?: \1\b){3,}', text)):
        return 'repeated words'
    return None


def tests():
    rnd = random.Random(2026)
    done = set()
    by = {}
    for r in load('cv-dev'):
        by.setdefault(r['speaker'], []).append(r)
    save(SETS / 'dev-cv.jsonl', [r for v in by.values() for r in random.Random(7).sample(v, 50)])
    save(SETS / 'test-cv.jsonl', load('cv-test'))
    rows = parliament()
    for name in ('sq_al', 'sq_xk'):
        sittings = collections.defaultdict(list)
        for r in rows:
            if r['source'] == name:
                sittings[r['group']].append(r)
        order = sorted(sittings)
        rnd.shuffle(order)
        for what in ('test', 'dev'):
            chosen, used = [], 0
            while used < MINUTES[what] * 60 and order:
                sitting = order.pop()
                done.add(sitting)
                good = [r for r in sittings[sitting] if why_not(r) is None]
                rnd.shuffle(good)
                for r in good:  # at most 9 minutes from one sitting, so that one speaker cannot decide the result
                    if sum(c['samples'] for c in chosen if c['group'] == sitting) < 9 * 60 * RATE:
                        chosen.append(r)
                used = sum(c['samples'] for c in chosen) / RATE
            save(SETS / f'{what}-{name}.jsonl', chosen)
            print(what, name, len(chosen), 'clips', round(used / 60), 'min', len({c['group'] for c in chosen}), 'sittings')
    gheg = load('gheg')
    save(SETS / 'test-gheg.jsonl', [r for r in gheg if r['speaker'] == 'gheg-spk02' and r['samples'] < 30 * RATE][::2])
    save(SETS / 'dev-gheg.jsonl', [r for r in gheg if r['speaker'] == 'gheg-spk01' and r['samples'] < 30 * RATE][::10])
    marks = {f.stem: [len(load(f)), hashlib.sha256(f.read_bytes()).hexdigest()[:16]] for f in sorted(SETS.glob('*.jsonl')) if f.stem[:4] in ('dev-', 'test')}
    (ROOT / 'evals/sets.json').write_text(json.dumps({'sets': marks, 'held out sittings': sorted(done)}, indent=1))


# YouTube videos with subtitles by the uploader. Read one by one before any scoring; the names are mine, the published ids are scrambled.
VIDEOS = {'dev': {'9db89090': 'Culture evening', '6de8c034': 'Political commentary'},
          'test': {'165731b8': 'Speech in parliament on road contracts', '906a7f56': 'Council debate, North Macedonia', 'd4a9de57': 'Student discussion, North Macedonia',
                   '0f51a2cc': 'Essay on emigration', '97183857': 'Health advice', '639dac8a': 'Municipal service', '69134f7c': 'Property tax', 'f6d86a9b': 'Rabies clinic',
                   'ee90a136': 'Land ownership'}}


def videos():
    rows = load('yodas-0001') + load('yodas-0002') + load('commons')
    for what, names in VIDEOS.items():
        chosen = [dict(r, title=t) for k, t in names.items() for r in rows if r['video'].startswith(k)]
        assert len(chosen) == len(names)
        if what == 'test':
            chosen += [dict(r, title='Testimony, Wikimedia Commons') for r in rows if r['video'] == 'kujto-hyrie']
        for r in chosen:
            r['segments'] = [s for s in r['segments'] if s[2] and not re.fullmatch(r'\[.*\]|\(.*\)', s[2])]
        save(SETS / f'{what}-video.jsonl', chosen)
        print(what, 'video', len(chosen), 'videos', round(sum(r['samples'] for r in chosen) / RATE / 60), 'min')


def video_voices():
    """A fingerprint every 6 s of each test video, so that its speakers can be kept out of training too."""
    path = SETS / 'test-video.voices.npy'
    if not path.exists():
        out = []
        for r in load(SETS / 'test-video.jsonl'):
            x = audio(r)
            for a, b, _ in r['segments']:
                if b - a >= 1.5:
                    out.append(fingerprint(x[int(a * RATE):int(b * RATE)]))
        np.save(path, np.stack(out).astype('float32'))
    return np.load(path)


def runs(text):
    w = normalise(text).split()
    return {' '.join(w[i:i + RUN]) for i in range(len(w) - RUN + 1)} or {' '.join(w)}


def held_out():
    """Texts and voices of every development and test set, YouTube and interview videos included."""
    texts, prints = set(), []
    for f in sorted(SETS.glob('*.jsonl')):
        if f.stem[:4] not in ('dev-', 'test'):
            continue
        rows = load(f)
        for r in rows:
            for t in [r['text']] if 'text' in r else [s[2] for s in r['segments']]:
                texts |= runs(t)
        if f.stem.startswith('test') and 'segments' not in rows[0]:
            prints.append(np.stack([voices(r['file'])[int(r['id'].rsplit('-', 1)[1])] for r in rows]))
    return texts, np.concatenate([*prints, video_voices()])


def pack(rows, rnd, longest=28.):
    """Joins clips of one source into windows close to 30 s: a window costs the same to train however empty it is."""
    by = collections.defaultdict(list)
    for r in rows:
        by[(r['source'], r['group'])].append(r)
    out, rest = [], collections.defaultdict(list)

    def fill(items):
        window, size = [], 0.
        for r in items:
            s, gap = r['samples'] / RATE, round(rnd.uniform(.1, .7), 2)
            if window and size + gap + s > longest:
                yield window
                window, size = [], 0.
            window.append({k: r[k] for k in ('file', 'start', 'samples', 'text')} | {'gap': gap})
            size += s + gap
        if window:
            yield window
    for (source, _), items in by.items():
        rnd.shuffle(items)
        for w in fill(items):
            if sum(p['samples'] for p in w) < 15 * RATE:
                rest[source] += [dict(p, source=source) for p in w]
            else:
                out.append({'source': source, 'pieces': w})
    for source, items in rest.items():
        out += [{'source': source, 'pieces': w} for w in fill(items)]
    rnd.shuffle(out)
    return out


def train():
    rnd = random.Random(1)
    held = set(json.loads((ROOT / 'evals/sets.json').read_text())['held out sittings'])
    texts, prints = held_out()
    dev = {r['id'] for f in SETS.glob('dev-*.jsonl') for r in load(f)}
    report, kept = collections.defaultdict(collections.Counter), []
    pools = {'cv': load('cv-train') + load('cv-dev'), 'gheg': [r for r in load('gheg') if r['speaker'] == 'gheg-spk01'], 'parliament': parliament()}
    if (CLIPS / 'youtube.jsonl').exists():
        pools['youtube'] = load('youtube')
    dev_people = {r['speaker'] for r in load(SETS / 'dev-cv.jsonl')}
    second = {}
    for f in (ROOT / 'runs/out').glob('*/agree.jsonl'):
        second |= {r['id']: r['hyp'] for r in load(f)}
    seen = set()
    for source, rows in pools.items():
        for r in rows:
            hours, name = r['samples'] / RATE / 3600, r['source']
            why = why_not(r) if source != 'gheg' else (None if r['samples'] <= 29 * RATE else 'too short or too long')
            if r['id'] in dev or r['group'] in held or r.get('speaker') in dev_people:
                why = 'in a development or test sitting or speaker'
            elif not why and runs(r['text']) & texts:
                why = 'shares 8 words in a row with a test text'
            elif not why and source != 'cv' and float((prints @ voices(r['file'])[int(r['id'].rsplit('-', 1)[1])]).max()) > SAME_VOICE:
                why = 'voice of a person in a test set'
            elif not why and r['id'] in second:
                a, b = normalise(r['text']), normalise(second[r['id']])
                if distance(a, b) > AGREE * len(a):
                    why = 'second model hears something else'
            if not why:
                key = normalise(r['text'])
                if len(key.split()) > 5 and key in seen:
                    why = 'same text twice'
                seen.add(key)
            report[name][why or 'kept'] += hours
            if not why:
                kept.append(r)
    windows = pack(kept, rnd)
    save(SETS / 'train.jsonl', windows)
    table = {k: {w: round(h, 2) for w, h in v.most_common()} for k, v in report.items()}
    table['windows'] = len(windows)
    table['hours kept'] = round(sum(r['samples'] for r in kept) / RATE / 3600, 2)
    (ROOT / 'evals/results').mkdir(exist_ok=True)
    (ROOT / 'evals/results/training-data.json').write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(table, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    {'tests': tests, 'videos': videos, 'train': train}[sys.argv[1]]()
