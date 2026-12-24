"""Puts words where the voice is.

Whisper's attention says which word belongs where, but it does not notice silence: after a pause it starts the next word at the end
of the previous one, so subtitles come up to a second early. The voice detector knows exactly where speech begins. A word that
stretches over a silence therefore moves to the speech after it, and ends where that speech ends.
"""
import numpy as np

STEP = 512 / 16000           # seconds in one step of the voice detector
LEVEL, GAP, AHEAD = .5, .12, .1  # how sure it must be, shortest silence, how far past its end a word may look for speech


def voice(audio):
    from faster_whisper.vad import get_vad_model
    audio = audio[:len(audio) // 512 * 512]
    return np.asarray(get_vad_model()(audio)).reshape(-1) if len(audio) else np.zeros(0)


def stretches(voice):
    """[(start, end)] of speech in seconds, joined over silences shorter than GAP."""
    on = np.flatnonzero(voice >= LEVEL)
    if not len(on):
        return []
    return [(r[0] * STEP, (r[-1] + 1) * STEP) for r in np.split(on, np.flatnonzero(np.diff(on) > GAP / STEP) + 1)]


def longest(text):
    return .35 + .12 * len(text)


def place(words, spoken):
    """Changes start and end of the words in place. Order never changes."""
    begins, floor = np.array([a for a, _ in spoken]), 0.
    for w in words:
        start = max(w.start, floor)
        end = max(w.end, start + .04)
        k = int(np.searchsorted(begins, end + AHEAD)) - 1  # the last speech that begins before the word ends, or just after
        if k >= 0 and spoken[k][0] > start:
            begin = spoken[k][0]
            loud = sum(max(0, min(end, b) - max(start, a)) for a, b in spoken[max(0, k - 20):k])
            just_said = k and start > spoken[k - 1][1] - .15
            if begin <= end - .06 or loud < .5 * (end - start) or just_said:
                start, end = begin, max(end, begin + .05 * len(w.text))
        k = int(np.searchsorted(begins, end)) - 1
        if k >= 0 and start < spoken[k][1] < end:
            end = spoken[k][1]
        w.start = round(float(start), 2)
        w.end = round(float(max(start + .04, min(end, start + longest(w.text)))), 2)
        floor = w.start + .04
    return words
