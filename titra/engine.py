"""Sound to words with times and confidence.

1. Voice detection finds where someone speaks (Silero, runs on the processor).
2. The speech is packed into windows of up to 28 s, cut at the longest pauses, so silence costs nothing.
3. Windows are read several at a time by Whisper, in CTranslate2.
4. A window whose text loops or is far too long for its length is read again in smaller pieces.
5. Every word gets a start, an end and a confidence from the model's own attention and token probabilities.
6. Words are moved to where the voice detector hears speech (titra/timing.py).
"""
import re, zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from titra.media import RATE
from titra.timing import place, stretches, voice

WINDOW, FRAMES = 30 * RATE, 3000


@dataclass
class Word:
    text: str
    start: float
    end: float
    sure: float  # 0 to 1

    dict = asdict


@dataclass
class Options:
    longest: float = 28.     # seconds in one window
    pause: float = .35       # shortest silence that separates two pieces of speech
    gap: float = 1.5         # a silence longer than this always starts a new window
    pad: float = .2          # kept around speech
    threshold: float = .4    # how sure the voice detector must be
    batch: int = 8
    beam: int = 2
    snap: bool = True        # move words to where the voice is (titra/timing.py)


def speech(audio, o):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    found = get_speech_timestamps(audio, VadOptions(threshold=o.threshold, min_silence_duration_ms=int(o.pause * 1000), speech_pad_ms=int(o.pad * 1000),
                                                    max_speech_duration_s=o.longest))
    return [(s['start'], s['end']) for s in found]


def windows(pieces, o):
    """Joins neighbouring speech into windows of at most `longest` seconds, cutting at the widest pause that fits."""
    out, group = [], []
    longest, gap = o.longest * RATE, o.gap * RATE

    def close(group):
        if not group:
            return []
        if group[-1][1] - group[0][0] <= longest:
            out.append((group[0][0], group[-1][1]))
            return []
        fits = [i for i in range(1, len(group)) if group[i - 1][1] - group[0][0] <= longest]
        if not fits:
            out.append(group[0])
            return close(group[1:])
        # the widest pause wins, but cutting early in the window is a waste, so late pauses count for more
        cut = max(fits, key=lambda i: (group[i][0] - group[i - 1][1] + .05 * RATE) * (group[i - 1][1] - group[0][0]))
        out.append((group[0][0], group[cut - 1][1]))
        return group[cut:]

    for piece in pieces:
        if group and piece[0] - group[-1][1] > gap:
            while group:
                group = close(group)
        group.append(piece)
        while group and group[-1][1] - group[0][0] > longest:
            group = close(group)
    while group:
        group = close(group)
    return out


def looping(text, seconds):
    """True if the text repeats itself or has more in it than anyone can say in that time."""
    if len(text) > 60 and len(text.encode()) / len(zlib.compress(text.encode())) > 2.4:
        return True
    if re.search(r'(\b[\w\' ]{2,40}?\b)(?:[\s,.]+\1\b){4,}', text.lower()):
        return True
    return len(text) > 40 + 32 * seconds


class Titra:
    def __init__(self, folder, device='auto', compute=None, options=None, threads=0):
        import ctranslate2, tokenizers
        from faster_whisper.feature_extractor import FeatureExtractor
        from titra.gpu import prepare
        card = prepare()
        if device == 'auto':
            device = 'cuda' if card else 'cpu'
        self.device, self.compute = device, compute or ('int8_float16' if device == 'cuda' else 'int8')
        self.o, self.ct2 = options or Options(), ctranslate2
        self.model = ctranslate2.models.Whisper(str(folder), device=device, compute_type=self.compute, intra_threads=threads)
        self.tok = tokenizers.Tokenizer.from_file(str(Path(folder) / 'tokenizer.json'))
        self.features = FeatureExtractor(feature_size=self.model.n_mels)
        self.end = self.tok.token_to_id('<|endoftext|>')
        self.prompt = [self.tok.token_to_id(t) for t in ('<|startoftranscript|>', '<|sq|>', '<|transcribe|>', '<|notimestamps|>')]

    def mel(self, x):
        x = np.pad(x[:WINDOW], (0, max(0, WINDOW - len(x))))
        return self.features(x, padding=0)[:, :FRAMES].astype('float32')

    def encode(self, waves):
        with ThreadPoolExecutor(6) as pool:
            batch = np.ascontiguousarray(np.stack(list(pool.map(self.mel, waves))))
        return self.model.encode(self.ct2.StorageView.from_array(batch), to_cpu=self.device == 'cuda' and len(self.model.device_index) > 1)

    def tokens(self, encoded, n, **more):
        out = self.model.generate(encoded, [self.prompt] * n, beam_size=self.o.beam, max_length=448, **more)
        return [[t for t in o.sequences_ids[0] if t < self.end] for o in out]

    def text(self, tokens):
        return self.tok.decode(tokens).strip()

    def words(self, encoded, tokens, waves):
        """Word times for a batch, from the cross-attention heads that follow the sound."""
        keep = [i for i, t in enumerate(tokens) if t]
        if not keep:
            return [[] for _ in tokens]
        frames = [min(FRAMES, int(len(w) / RATE * 100)) for w in waves]
        # align() wants every item of the encoded batch, so empty ones get a single full stop
        filled = [t or self.tok.encode('.', add_special_tokens=False).ids for t in tokens]
        found = self.model.align(encoded, self.prompt[:3], filled, frames, median_filter_width=7)
        return [self.split(t, f, len(w) / RATE) if t else [] for t, f, w in zip(tokens, found, waves)]

    def split(self, tokens, found, length):
        starts = {}
        for token, frame in found.alignments:
            starts.setdefault(token, frame * .02)
        probs = found.text_token_probs
        words, first = [], 0
        for i in range(1, len(tokens) + 1):
            if i < len(tokens) and not self.tok.id_to_token(tokens[i]).startswith('Ġ'):
                continue
            text = self.tok.decode(tokens[first:i]).strip()
            if text:
                begin = starts.get(first, words[-1].end if words else 0.)
                finish = starts.get(i, length) if i < len(tokens) else max([starts.get(len(tokens), length), begin + .1])
                sure = float(np.exp(np.mean(np.log(np.maximum(probs[first:i], 1e-6)))))
                words.append(Word(text, begin, max(begin + .02, min(finish, length)), sure))
            first = i
        return words

    def read(self, waves, depth=0):
        """Words for each wave (up to 30 s each), times counted from its own start."""
        encoded = self.encode(waves)
        tokens = self.tokens(encoded, len(waves))
        bad = [i for i, t in enumerate(tokens) if looping(self.text(t), len(waves[i]) / RATE)]
        out = self.words(encoded, [[] if i in bad else t for i, t in enumerate(tokens)], waves)
        for i in bad:
            out[i] = self.again(waves[i], depth)
        return out

    def again(self, wave, depth):
        """A window that went wrong: halves it at its quietest point. The last try forbids repeating three words."""
        if depth < 2 and len(wave) > 6 * RATE:
            middle = wave[len(wave) // 3:2 * len(wave) // 3]
            loud = np.convolve(middle ** 2, np.ones(RATE // 5), 'same')
            cut = len(wave) // 3 + int(np.argmin(loud))
            left, right = (self.read([part], depth + 1)[0] for part in (wave[:cut], wave[cut:]))
            for w in right:
                w.start, w.end = w.start + cut / RATE, w.end + cut / RATE
            return left + right
        encoded = self.encode([wave])
        tokens = self.tokens(encoded, 1, no_repeat_ngram_size=3)
        return [] if looping(self.text(tokens[0]), len(wave) / RATE) else self.words(encoded, tokens, [wave])[0]

    def transcribe(self, audio, progress=None):
        """audio: float32 at 16 kHz. Returns every word in order."""
        parts, words = windows(speech(audio, self.o), self.o), []
        spoken = stretches(voice(audio))
        order = sorted(range(len(parts)), key=lambda i: i // (4 * self.o.batch) * 1e9 - (parts[i][1] - parts[i][0]))
        done, total, got = 0, sum(b - a for a, b in parts) or 1, {}
        for k in range(0, len(order), self.o.batch):
            some = order[k:k + self.o.batch]
            for i, found in zip(some, self.read([audio[slice(*parts[i])] for i in some])):
                at = parts[i][0] / RATE
                got[i] = place([Word(w.text, w.start + at, w.end + at, round(w.sure, 3)) for w in found], spoken if self.o.snap else [])
                done += parts[i][1] - parts[i][0]
            if progress:
                progress(done / total, [w for i in sorted(got) for w in got[i]])
        for i in range(len(parts)):
            words += got[i]
        return words
