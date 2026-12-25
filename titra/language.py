"""Is it Albanian at all? The subtitle model only knows Albanian: given English it writes Albanian nonsense.

A small, untouched Whisper listens to a few places in the video first. It only says no when it is sure of another language,
because a wrong no is worse than a wrong yes: dialects and very short videos are hard for it.
"""
import numpy as np

from titra.media import RATE

PIECE, PLACES = 20 * RATE, 5
ALBANIAN, OTHER, SHORT = .15, .8, .95  # chosen on practice clips; SHORT is for videos with only one stretch to listen to


def places(pieces):
    """Up to five stretches of about 20 s with the most speech, spread over the video. `pieces` is (start, end) of speech."""
    groups, now = [], []
    for a, b in pieces:
        if now and b - now[0][0] > PIECE:
            groups.append(now)
            now = []
        now.append((a, min(b, a + PIECE)))
    groups += [now] if now else []
    if len(groups) <= PLACES:
        return groups
    parts = np.array_split(np.arange(len(groups)), PLACES)
    return [groups[max(p, key=lambda i: sum(b - a for a, b in groups[i]))] for p in parts]


def verdict(heard):
    """The other language, when it is surely not Albanian; otherwise None. `heard` is one {language: probability} for each place."""
    if not heard:
        return None
    mean = {k: sum(h.get(k, 0) for h in heard) / len(heard) for k in set().union(*heard)}
    best = max(mean, key=mean.get)
    return best if best != 'sq' and mean[best] >= (OTHER if len(heard) > 1 else SHORT) and mean.get('sq', 0) < ALBANIAN and all(h.get('sq', 0) < .5 for h in heard) else None


class Language:
    def __init__(self, folder):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(str(folder), device='cpu', compute_type='int8', cpu_threads=4)

    def other(self, sound, pieces):
        return verdict([dict(self.model.detect_language(sound[g[0][0]:g[-1][1]])[2]) for g in places(pieces)])
