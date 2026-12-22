"""Words to subtitles that are easy to read, and SRT and VTT files.

Rules: at most 2 lines of 42 letters, at most 7 s, a new subtitle after a full stop or a pause, no line that ends in a small
word that belongs to the next one (të, e, në, për ...), and enough time on screen to read it.
"""
import re

WIDTH, LINES, LONGEST, SHORTEST, PAUSE, SPEED = 42, 2, 7., 1., .7, 17
LEANS_ON_NEXT = set('të e i së a në me për nga dhe ose që se si te tek mbi nën pa deri prej do nuk s\' mos ka kanë është janë ishte një ku kur sepse por u po kjo ky kjo këtë ndër mes gjatë pas para edhe apo as më'.split())


def _fits(words):
    return len(wrap(' '.join(w['text'] for w in words))) <= LINES


def wrap(text):
    """Best way to put a text on lines: even lengths, no break after a word that leans on the next."""
    words = text.split()
    if len(text) <= WIDTH or len(words) < 2:
        return [text]
    best = None
    for i in range(1, len(words)):
        a, b = ' '.join(words[:i]), ' '.join(words[i:])
        if len(a) > WIDTH or len(b) > WIDTH:
            continue
        cost = abs(len(a) - len(b)) + 14 * _leans(words[i - 1]) - 10 * (words[i - 1][-1] in ',.;:?!')
        if best is None or cost < best[0]:
            best = cost, [a, b]
    if best:
        return best[1]
    lines, line = [], ''  # too long for two lines: plain filling
    for w in words:
        if line and len(line) + 1 + len(w) > WIDTH:
            lines.append(line)
            line = w
        else:
            line = f'{line} {w}'.strip()
    return lines + [line]


def _leans(word):
    return word.lower().strip('.,;:?!"') in LEANS_ON_NEXT and word[-1] not in '.,;:?!'


def _split(words):
    """One stretch of speech that is too long: cut where it hurts least, near the middle if nothing else decides."""
    if len(words) < 2 or (_fits(words) and words[-1]['end'] - words[0]['start'] <= LONGEST):
        return [words]
    size, best = sum(len(w['text']) + 1 for w in words), None
    at = 0
    for i in range(1, len(words)):
        at += len(words[i - 1]['text']) + 1
        gap = words[i]['start'] - words[i - 1]['end']
        cost = abs(at / size - .5) * 4 + 2 * _leans(words[i - 1]['text']) - 1.5 * (words[i - 1]['text'][-1] in ',;:') - min(gap, .5) * 3
        if best is None or cost < best[0]:
            best = cost, i
    return _split(words[:best[1]]) + _split(words[best[1]:])


def cues(words):
    """words: dicts with text, start, end, sure. Returns subtitles: start, end and their words."""
    groups, group = [], []
    for w in words:
        if group and (w['start'] - group[-1]['end'] > PAUSE or re.search(r'[.?!…]["”]?$', group[-1]['text'])):
            groups.append(group)
            group = []
        group.append(w)
    groups += [group] if group else []
    joined = []
    for g in groups:  # very short sentences share a subtitle with their neighbour
        if joined and g[0]['start'] - joined[-1][-1]['end'] < .4 and len(' '.join(w['text'] for w in joined[-1] + g)) <= WIDTH \
                and g[-1]['end'] - joined[-1][0]['start'] <= LONGEST:
            joined[-1] = joined[-1] + g
        else:
            joined.append(g)
    parts = [p for g in joined for p in _split(g)]
    out = []
    for i, p in enumerate(parts):
        text = ' '.join(w['text'] for w in p)
        after = parts[i + 1][0]['start'] if i + 1 < len(parts) else p[-1]['end'] + 10
        end = max(p[-1]['end'] + .15, p[0]['start'] + max(SHORTEST, len(text) / SPEED))
        out.append({'start': round(p[0]['start'], 2), 'end': round(max(p[0]['start'] + .2, min(end, after - .04, p[-1]['end'] + 2)), 2), 'words': p})
    return out


def text_of(cue):
    return cue['text'] if 'text' in cue else ' '.join(w['text'] for w in cue['words'])


def clock(seconds, mark):
    ms = max(0, round(seconds * 1000))
    return f'{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}{mark}{ms % 1000:03}'


def srt(items):
    return ''.join(f'{i}\n{clock(c["start"], ",")} --> {clock(c["end"], ",")}\n' + '\n'.join(wrap(text_of(c))) + '\n\n'
                   for i, c in enumerate((c for c in items if text_of(c).strip()), 1))


def vtt(items):
    safe = lambda t: t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    return 'WEBVTT\n\n' + ''.join(f'{clock(c["start"], ".")} --> {clock(c["end"], ".")}\n' + '\n'.join(map(safe, wrap(text_of(c)))) + '\n\n'
                                  for c in items if text_of(c).strip())
