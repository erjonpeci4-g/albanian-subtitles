"""Makes the app's small example videos from the originals on Wikimedia Commons. python -m pipeline.examples

The pictures are made smaller and saved as MP4, nothing else is changed. Credits go to app/examples/credits.json.
"""
import json, re

import av

from pipeline.store import ROOT

FROM, TO = ROOT / 'data/raw/commons', ROOT / 'app/examples'
CHOSEN = {'lajme': ('Posta, KEK-u e KED-si vazhdojnë punën', 540, 'T7'), 'wikipedia': ('Si funksionon Wikipedia', 640, 'Vyolltsa')}


def shrink(source, target, height):
    with av.open(str(source)) as a, av.open(str(target), 'w', options={'movflags': 'faststart'}) as b:
        v, s = a.streams.video[0], a.streams.audio[0]
        v.thread_type = 'AUTO'
        width = round(v.codec_context.width * height / v.codec_context.height / 2) * 2
        out = b.add_stream('libx264', rate=25, options={'crf': '27', 'preset': 'medium', 'threads': '3'})
        out.width, out.height, out.pix_fmt = width, height, 'yuv420p'
        sound = b.add_stream('aac', rate=48000)
        sound.bit_rate = 96000
        shown = -1
        for packet in a.demux(v, s):
            for frame in packet.decode():
                if packet.stream is s:
                    b.mux(sound.encode(frame))
                    continue
                n = round(frame.time * 25)  # one steady picture rate
                if n <= shown:
                    continue
                shown, frame = n, frame.reformat(width, height, 'yuv420p')
                frame.pts, frame.time_base = n, out.codec_context.time_base
                b.mux(out.encode(frame))
        b.mux(out.encode())
        b.mux(sound.encode())


if __name__ == '__main__':
    TO.mkdir(parents=True, exist_ok=True)
    meta, credits = json.loads((FROM / 'meta.json').read_text(encoding='utf8')), []
    for id, (title, height, by) in CHOSEN.items():
        shrink(FROM / f'{id}.webm', TO / f'{id}.mp4', height)
        credits.append({'id': id, 'file': f'{id}.mp4', 'title': title, 'by': by, 'licence': meta[id]['licence'], 'page': meta[id]['page'], 'changes': 'made smaller'})
        print(id, round((TO / f'{id}.mp4').stat().st_size / 1e6, 1), 'MB')
    (TO / 'credits.json').write_text(json.dumps(credits, ensure_ascii=False, indent=1), encoding='utf8')
