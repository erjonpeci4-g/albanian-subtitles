"""Downloads the speech sources used here from their public homes (no account needed), about 7 GB.

python get_data.py [cv|gheg|yodas|parliament|noise ...]     Safe to stop and run again: finished files are kept.
Parliament speech is 11 GB in full. By default every 5th training file is taken, spread over the whole
period, plus all of the published test files. python get_data.py parliament --every 1 takes everything.
"""
import argparse, json, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parent / 'data/raw'
HF = 'https://huggingface.co'
SOURCES = {  # name: [(dataset, folder, take every nth file, pattern of the files this applies to)]
    'cv': [('fsicoli/common_voice_22_0', 'audio/sq', 1, ''), ('fsicoli/common_voice_22_0', 'transcript/sq', 1, '')],
    'gheg': [('facebook/omnilingual-asr-corpus', 'data/aln_Latn', 1, '')],
    'yodas': [('espnet/yodas3.1', 'data/sq', 1, '')],
    'parliament': [('disco-eth/WorldSpeech', 'data/sq_al', 5, 'train-'), ('disco-eth/WorldSpeech', 'data/sq_xk', 5, 'train-')],
    'noise': [('0x3/musan-noise', 'noise', 6, ''), ('livekit/musan-music', 'data', 25, '')],  # MUSAN: background sounds and music
}


def curl(*args):
    return subprocess.run(['curl', '-4', '-sSL', '--fail', '--retry', '8', '--retry-all-errors', *args], check=True, capture_output=True).stdout


def files(name, every=None):
    for repo, folder, nth, pattern in SOURCES[name]:
        found = [f for f in json.loads(curl(f'{HF}/api/datasets/{repo}/tree/main/{folder}?recursive=true')) if f['type'] == 'file']
        some = [f for f in found if pattern in f['path']][::every or nth]
        for f in some + [f for f in found if pattern not in f['path']]:
            yield f'{HF}/datasets/{repo}/resolve/main/{f["path"]}', RAW / name / f['path'], f['size']


PIECE = 32 << 20


def fetch(job):
    """Large files come in 32 MB pieces, four at a time, so a dropped connection costs little."""
    url, path, size = job
    if path.exists() and path.stat().st_size == size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    if size <= PIECE:
        curl(url, '-o', str(part))
    else:
        folder = path.with_name(path.name + '.pieces')
        folder.mkdir(exist_ok=True)

        def piece(at):
            end = min(at + PIECE, size) - 1
            target = folder / str(at)
            for _ in range(20):
                if target.exists() and target.stat().st_size == end - at + 1:
                    return target
                try:
                    curl('-r', f'{at}-{end}', '--speed-limit', '20000', '--speed-time', '20', url, '-o', str(target))
                except subprocess.CalledProcessError:
                    pass
            raise RuntimeError(f'{path.name}: could not be downloaded, run this again')
        with ThreadPoolExecutor(4) as pool, open(part, 'wb') as f:
            for done in pool.map(piece, range(0, size, PIECE)):
                f.write(done.read_bytes())
        shutil.rmtree(folder)
    if part.stat().st_size != size:
        part.unlink()
        raise RuntimeError(f'{path.name}: wrong size, run this again')
    part.replace(path)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('names', nargs='*', default=list(SOURCES))
    args.add_argument('--every', type=int)
    args = args.parse_args()
    for name in args.names:
        jobs = sorted(files(name, args.every), key=lambda j: j[2] > 1e9)
        print(f'{name}: {len(jobs)} files, {sum(j[2] for j in jobs) / 1e9:.1f} GB', flush=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(fetch, jobs))
        print(f'{name}: done', flush=True)
