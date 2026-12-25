"""The app: keeps videos on this computer, subtitles them one after another, and serves the page."""
import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import numpy as np
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from titra.engine import speech
from titra.lines import cues, srt, vtt
from titra.media import RATE, decode

HERE = Path(__file__).resolve().parent
STORE, EXAMPLES, MODEL = HERE / 'data/app', HERE / 'app/examples', Path(os.environ.get('TITRA_MODEL', HERE / 'models/titra-sq'))
LANGUAGE = HERE / 'models/language'
PORT = 8016
UNSURE = .7  # words below this confidence are marked; chosen on development videos (see PLAN.md)

app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost'])
videos, waiting, lock = {}, queue.Queue(), threading.RLock()
model = {'state': 'loading'}


@app.middleware('http')
async def only_this_page(request: Request, call_next):
    """Other websites open in the same browser can't add, change or delete videos."""
    origin = request.headers.get('origin')
    if origin and origin not in (f'http://127.0.0.1:{PORT}', f'http://localhost:{PORT}'):
        return Response(status_code=403)
    return await call_next(request)


# Storage: one folder for each video, with the file itself and one JSON file

def save(v):
    with lock:
        if v['id'] in videos:
            path = STORE / v['id'] / 'video.json'
            path.with_suffix('.tmp').write_text(json.dumps(v, ensure_ascii=False), encoding='utf-8')
            path.with_suffix('.tmp').replace(path)


def new(name, example=None):
    v = dict(id=uuid.uuid4().hex[:12], name=Path(name).stem[:120] or 'video', file='video' + (Path(name).suffix.lower()[:6] or '.mp4'),
             added=time.time(), state='waiting', progress=0, cues=[], example=example)
    (STORE / v['id']).mkdir(parents=True)
    return v


def enter(v):
    with lock:
        videos[v['id']] = v
    save(v)
    waiting.put(v['id'])
    return {'id': v['id']}


def get(id):
    if id not in videos:
        raise HTTPException(404)
    return videos[id]


# Reading

def read(titra, language, v):
    try:
        sound = decode(str(STORE / v['id'] / v['file']))
    except Exception:
        return dict(state='failed', problem='sound')
    if len(sound) < RATE // 2:
        return dict(state='failed', problem='sound')
    v['seconds'] = len(sound) / RATE
    sound = sound.astype('float32') / 32768
    size = max(1, len(sound) // 1200)
    peaks = np.abs(sound[:len(sound) // size * size]).reshape(-1, size).max(1)
    v['wave'] = [round(float(p), 2) for p in peaks / max(.05, peaks.max())]
    if language and not v.get('anyway') and (other := language.other(sound, speech(sound, titra.o))):
        return dict(state='failed', problem='language', heard=other)
    started = time.perf_counter()

    def progress(done, words):
        v['progress'] = round(done, 3)
        v['cues'] = [dict(c, id=i) for i, c in enumerate(cues([w.dict() for w in words]))]

    progress(1, titra.transcribe(sound, progress))
    return dict(state='ready' if v['cues'] else 'failed', problem=None if v['cues'] else 'speech', took=round(time.perf_counter() - started, 1))


def worker():
    from titra.engine import Titra
    from titra.language import Language
    try:
        titra = Titra(MODEL, os.environ.get('TITRA_DEVICE', 'auto'))
        language = Language(LANGUAGE) if (LANGUAGE / 'model.bin').exists() else None
        model.update(state='ready', device=titra.device)
    except Exception as e:
        return model.update(state='failed', problem=str(e)[:300])
    while True:
        v = videos.get(waiting.get())
        if not v:
            continue
        v['state'] = 'reading'
        try:
            v.update(read(titra, language, v))
        except Exception as e:
            print('failed:', repr(e), flush=True)
            v.update(state='failed', problem='memory' if 'memory' in str(e).lower() else 'other')
        save(v)


# Page and its requests

@app.get('/')
def page():
    return FileResponse(HERE / 'app/page.html', headers={'Cache-Control': 'no-store'})


@app.get('/fonts/{name}')
def font(name: str):
    path = HERE / 'app/fonts' / Path(name).name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get('/api/state')
def state():
    with lock:
        items = [{k: v.get(k) for k in ('id', 'name', 'state', 'progress', 'seconds', 'problem', 'heard')} for v in sorted(videos.values(), key=lambda v: -v['added'])]
    return {'model': model, 'unsure': UNSURE, 'videos': items,
            'examples': json.loads((EXAMPLES / 'credits.json').read_text(encoding='utf-8')) if (EXAMPLES / 'credits.json').exists() else []}


@app.post('/api/videos')
async def upload(request: Request, name: str = 'video.mp4'):
    v = new(name)
    path, size = STORE / v['id'] / v['file'], 0
    try:
        with open(path, 'wb') as f:
            async for chunk in request.stream():
                f.write(chunk)
                size += len(chunk)
    except Exception:
        shutil.rmtree(path.parent, ignore_errors=True)
        raise
    if not size:
        shutil.rmtree(path.parent, ignore_errors=True)
        raise HTTPException(400)
    return enter(v)


@app.post('/api/examples/{name}')
def example(name: str):
    found = next((e for e in state()['examples'] if e['id'] == name), None)
    if not found:
        raise HTTPException(404)
    old = next((v for v in videos.values() if v.get('example') == name and v['state'] != 'failed'), None)
    if old:
        return {'id': old['id']}
    v = new(found['file'], name)
    v['name'] = found['title']
    shutil.copyfile(EXAMPLES / found['file'], STORE / v['id'] / v['file'])
    return enter(v)


@app.get('/api/videos/{id}')
def one(id: str):
    return get(id)


@app.post('/api/videos/{id}/anyway')
def anyway(id: str):
    """The language check can be wrong, so the person has the last word."""
    v = get(id)
    if v.get('problem') != 'language':
        raise HTTPException(409)
    v.update(state='waiting', problem=None, anyway=True, progress=0)
    save(v)
    waiting.put(id)
    return {'id': id}


@app.get('/api/videos/{id}/media')
def media(id: str):
    v = get(id)
    return FileResponse(STORE / v['id'] / v['file'])


@app.put('/api/videos/{id}/cues')
def change(id: str, items: list = Body()):
    v = get(id)
    if v['state'] != 'ready':
        raise HTTPException(409)
    clean = []
    for c in items:
        text = re.sub(r'\s+', ' ', str(c['text'])).strip()
        start, end = float(c['start']), float(c['end'])
        if not (0 <= start < end < 1e6):
            raise HTTPException(400)
        words = [{k: w.get(k) for k in ('text', 'start', 'end', 'sure')} for w in c.get('words') or []]
        clean.append({'id': int(c['id']), 'start': round(start, 2), 'end': round(end, 2), 'text': text, 'words': words})
    v['cues'] = sorted(clean, key=lambda c: c['start'])
    save(v)
    return {'saved': len(clean)}


@app.get('/api/videos/{id}/subtitles.{kind}')
def export(id: str, kind: str):
    v = get(id)
    if kind not in ('srt', 'vtt') or v['state'] != 'ready':
        raise HTTPException(404)
    text = srt(v['cues']) if kind == 'srt' else vtt(v['cues'])
    return Response(text.encode('utf-8'), media_type='application/x-subrip' if kind == 'srt' else 'text/vtt',
                    headers={'Content-Disposition': f"attachment; filename*=UTF-8''{quote(v['name'])}.{kind}"})


@app.delete('/api/videos/{id}')
def remove(id: str):
    get(id)
    with lock:
        videos.pop(id)
    shutil.rmtree(STORE / Path(id).name, ignore_errors=True)
    return {}


def restore():
    for path in STORE.glob('*/video.json'):
        v = json.loads(path.read_text(encoding='utf-8'))
        videos[v['id']] = v
        if v['state'] in ('waiting', 'reading'):
            v.update(state='waiting', progress=0, cues=[])
            waiting.put(v['id'])


if __name__ == '__main__':
    STORE.mkdir(parents=True, exist_ok=True)
    restore()
    threading.Thread(target=worker, daemon=True).start()
    uvicorn.run(app, host='127.0.0.1', port=PORT, log_level='warning')
