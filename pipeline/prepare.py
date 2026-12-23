"""Turns each downloaded source into clips with text. python -m pipeline.prepare cv gheg yodas parliament"""
import collections, csv, io, json, re, sys, tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from pipeline.store import RATE, ROOT, decode, workers, write
from titra.text import clean

RAW = ROOT / 'data/raw'


def _decode(data):
    try:
        return decode(io.BytesIO(data))
    except Exception:
        return None


def decoded(pool, items):
    """items: (bytes, row). Yields (audio, row), dropping files that cannot be read."""
    items = list(items)
    for audio, (_, row) in zip(pool.map(_decode, [i[0] for i in items], chunksize=16), items):
        if audio is not None and len(audio) > RATE // 4:
            yield audio, row


def cv(pool):
    for split in ('train', 'dev', 'test'):
        rows = csv.DictReader(open(RAW / f'cv/transcript/sq/{split}.tsv', encoding='utf8'), delimiter='\t', quoting=csv.QUOTE_NONE)
        text = {r['path']: r for r in rows}
        with tarfile.open(RAW / f'cv/audio/sq/{split}/sq_{split}_0.tar') as tar:
            items = []
            for m in tar:
                r = text.get(Path(m.name).name)
                if m.isfile() and r:
                    items.append((tar.extractfile(m).read(), {'text': clean(r['sentence']), 'speaker': 'cv-' + r['client_id'][:12],
                                                              'group': 'cv-' + r['client_id'][:12], 'accent': r['accents'], 'source': 'cv'}))
        write(f'cv-{split}', decoded(pool, items))


def gheg(pool):
    items = []
    for f in sorted((RAW / 'gheg').rglob('*.parquet')):
        for r in pq.read_table(f).to_pylist():
            data = r['audio']['bytes'] if isinstance(r['audio'], dict) else r['audio']
            items.append((data, {'text': clean(r['raw_text']), 'speaker': 'gheg-' + r['speaker_id'], 'group': 'gheg-' + r['speaker_id'],
                                 'prompt': r['prompt_id'], 'source': 'gheg'}))
    write('gheg', decoded(pool, items))


def yodas(pool, shards):
    """Whole videos, with the uploader's or YouTube's own subtitles kept as timed segments."""
    for shard in shards:
        rows = {r['id']: r for r in pq.read_table(RAW / f'yodas/data/sq/metadata/{shard}.parquet').to_pylist()}
        items = []
        with tarfile.open(RAW / f'yodas/data/sq/audio/{shard}.tar') as tar:
            for m in tar:
                r = rows.get(Path(m.name).stem)
                if not (m.isfile() and m.name.endswith('.webm') and r):
                    continue
                segments = json.loads(r['transcript']) if r['transcript'] else []
                items.append((tar.extractfile(m).read(), {
                    'video': r['id'], 'group': 'yt-' + r['id'][:12], 'source': 'youtube', 'locale': r['locale_lang'],
                    'captions': 'youtube' if any(s.get('words') for s in segments) else 'uploader',
                    'segments': [[s['start'] / 1000, (s['start'] + s['duration']) / 1000, clean(s['text'])] for s in segments]}))
        write(f'yodas-{shard}', decoded(pool, items))


def srt_segments(text):
    """[[start, end, text]] from an .srt file"""
    out, at = [], lambda t: sum(float(x) * k for x, k in zip(t.replace(',', '.').split(':'), (3600, 60, 1)))
    for block in re.split(r'\n\s*\n', text.replace('\r', '').strip('\ufeff\n ')):
        lines = block.split('\n')
        i = next((i for i, x in enumerate(lines) if '-->' in x), None)
        if i is not None:
            a, b = lines[i].split('-->')
            out.append([at(a), at(b.split()[0]), clean(re.sub('<[^>]+>', '', ' '.join(lines[i + 1:])))])
    return out


def commons(pool):
    """The testimony from Wikimedia Commons that has Albanian subtitles written by people."""
    folder = RAW / 'commons'
    write('commons', decoded(pool, [((folder / 'intervista.webm').read_bytes(), {
        'video': 'kujto-hyrie', 'group': 'kujto-hyrie', 'source': 'commons', 'captions': 'uploader',
        'segments': srt_segments((folder / 'intervista.sq.srt').read_text(encoding='utf8'))})]))


def noise(pool):
    """Background noise and music, only for mixing under speech in training."""
    folder = RAW / 'noise'
    write('noise', decoded(pool, [(f.read_bytes(), {'text': '', 'source': 'noise', 'group': 'noise'}) for f in sorted(folder.rglob('*.wav'))]))

    def music():
        for f in sorted(folder.rglob('*.parquet')):
            for batch in pq.ParquetFile(f).iter_batches(16, columns=['audio']):
                yield from decoded(pool, [(r['audio']['bytes'], {'text': '', 'source': 'music', 'group': 'music'}) for r in batch.to_pylist()])
    write('music', music())


def parliament(pool, names=('sq_al', 'sq_xk')):
    keep = ['human_transcript', 'asr_transcript', 'cer', 'snr', 'dnsmos_ovr', 'duration', 'source', 'source_url', 'source_start_s', 'source_end_s', 'session_date']
    left_out = collections.Counter()
    for name in names:
        for part in ('test', 'train'):
            def items():
                for f in sorted((RAW / f'parliament/data/{name}').glob(f'{part}-*.parquet')):
                    batch = []
                    for r in pq.read_table(f, columns=['audio', *keep]).to_pylist():
                        if 'parl' not in r['source'].lower() and 'assembly' not in r['source'].lower() and 'kuvend' not in r['source'].lower():
                            left_out[r['source']] += r['duration'] / 3600  # audiobooks of translated novels: rights unclear
                            continue
                        batch.append((r['audio']['bytes'], {
                            'text': clean(r['human_transcript']), 'asr': clean(r['asr_transcript'] or ''), 'cer': r['cer'], 'snr': r['snr'],
                            'mos': r['dnsmos_ovr'], 'group': f'{name}-{r["session_date"]}', 'recording': re.sub(r'.*/', '', r['source_url'] or ''),
                            'from': r['source_start_s'], 'to': r['source_end_s'], 'published': part, 'shard': f.stem, 'source': name}))
                    yield from decoded(pool, batch)
            write(f'{name}-{part}', items())
    print('left out, hours:', dict(left_out), flush=True)


if __name__ == '__main__':
    with ProcessPoolExecutor(workers()) as pool:
        for what in sys.argv[1:]:
            name, _, arg = what.partition(':')
            {'cv': cv, 'gheg': gheg, 'parliament': parliament, 'yodas': yodas, 'commons': commons, 'noise': noise}[name](pool, *([arg.split(',')] if arg else []))
