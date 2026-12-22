from titra.lines import LONGEST, WIDTH, clock, cues, srt, vtt, wrap


def said(text, start=0., each=.3, gaps={}):
    words, t = [], start
    for i, w in enumerate(text.split()):
        t += gaps.get(i, 0)
        words.append({'text': w, 'start': round(t, 2), 'end': round(t + each - .02, 2), 'sure': .9})
        t += each
    return words


LONG = ('Sot në Prishtinë u mbajt një takim i gjatë për çështjen e arsimit dhe të gjithë drejtorët e shkollave kërkuan '
        'më shumë mësues për klasat e para sepse numri i nxënësve është rritur shumë këtë vit')


def test_subtitles_are_readable():
    out = cues(said(LONG))
    assert ' '.join(w['text'] for c in out for w in c['words']) == LONG  # nothing lost, nothing added
    for c, after in zip(out, out[1:] + [None]):
        lines = wrap(' '.join(w['text'] for w in c['words']))
        assert len(lines) <= 2 and all(len(x) <= WIDTH for x in lines)
        assert c['end'] - c['start'] <= LONGEST + 2
        assert not after or c['end'] <= after['start']


def test_no_break_after_small_words():
    assert wrap('Kryeministri u takua sot me ministrin e arsimit në Tiranë')[0].split()[-1] not in ('me', 'e', 'në')


def test_pause_and_full_stop_start_a_new_subtitle():
    assert len(cues(said('Mirëmbrëma të gjithëve në studio. Sot kemi një mysafir të veçantë me ne.'))) == 2
    assert len(cues(said('kjo është e para kjo është e dyta', gaps={4: 1.5}))) == 2


def test_files():
    items = [{'start': 1.5, 'end': 3661.25, 'text': 'A < B'}, {'start': 5, 'end': 6, 'text': ' '}]
    assert srt(items) == '1\n00:00:01,500 --> 01:01:01,250\nA < B\n\n'
    assert vtt(items) == 'WEBVTT\n\n00:00:01.500 --> 01:01:01.250\nA &lt; B\n\n'
    assert clock(59.9996, '.') == '00:01:00.000'
