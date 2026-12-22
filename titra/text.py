"""Rules for comparing Albanian text, and word and character error rates.

Before two texts are compared, both go through normalise():
1. Unicode NFC; Cyrillic look-alikes of ë and Turkish/Croatian typing of ç are put right.
2. Lower case. Curly quotes become straight; an apostrophe inside a word stays (s'ka, t'i), at its edge it goes.
3. Digits become Albanian words (2023 = dy mijë e njëzet e tre), % becomes përqind, 5-të becomes pestë.
4. Everything that is not a letter, digit or inner apostrophe becomes a space, hyphens included.
5. Tags such as <laugh>, [muzikë] and (duartrokitje) are dropped.
ë and ç are kept, because leaving them out is a real spelling mistake. loose() also folds them, to show how much they cost.
"""
import re, unicodedata

ONES = ['zero', 'një', 'dy', 'tre', 'katër', 'pesë', 'gjashtë', 'shtatë', 'tetë', 'nëntë', 'dhjetë']
TENS = {2: 'njëzet', 3: 'tridhjetë', 4: 'dyzet', 5: 'pesëdhjetë', 6: 'gjashtëdhjetë', 7: 'shtatëdhjetë', 8: 'tetëdhjetë', 9: 'nëntëdhjetë'}
ORDINALS = {1: 'parë', 2: 'dytë', 3: 'tretë', 4: 'katërt', 5: 'pestë', 6: 'gjashtë', 7: 'shtatë', 8: 'tetë', 9: 'nëntë', 10: 'dhjetë'}
LOOKALIKE = str.maketrans({'ė': 'ë', 'Ė': 'Ë', 'ё': 'ë', 'Ё': 'Ë', 'є': 'e', 'ĕ': 'ë', 'ē': 'ë', 'ć': 'ç', 'č': 'ç', 'ҫ': 'ç', '’': "'", '‘': "'", '`': "'", '´': "'", 'ʼ': "'", '′': "'"})
TAG = re.compile(r'<[^>]{1,30}>|\[[^\]]{1,40}\]|\([^)]{1,40}\)')
NUMBER = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?!\d)|\d+")


def number_words(n):
    if n <= 10:
        return ONES[n]
    if n < 20:
        return ONES[n - 10] + 'mbëdhjetë'
    if n < 100:
        return TENS[n // 10] + (' e ' + ONES[n % 10] if n % 10 else '')
    if n < 1000:
        return ONES[n // 100] + 'qind' + (' e ' + number_words(n % 100) if n % 100 else '')
    for size, one, many in ((10**9, 'miliard', 'miliardë'), (10**6, 'milion', 'milionë'), (1000, 'mijë', 'mijë')):
        if n >= size:
            head = number_words(n // size) + ' ' + (one if n // size == 1 else many)
            return head + (' e ' + number_words(n % size) if n % size else '')


def _number(m):
    digits = re.sub(r'\D', '', m[0])
    return f' {number_words(int(digits))} ' if len(digits) < 13 else ' '.join(ONES[int(d)] for d in digits)


def clean(text):
    """Tidies spelling of characters without changing what is written. Used for training labels too."""
    text = unicodedata.normalize('NFC', text).translate(LOOKALIKE)
    text = text.replace('“', '"').replace('”', '"').replace('„', '"').replace('\u00ad', '').replace('\ufeff', '')
    return re.sub(r'\s+', ' ', text).strip()


def normalise(text):
    text = TAG.sub(' ', clean(text)).lower()
    text = re.sub(r"\b(\d{1,2})[-']?t[ëe]\b", lambda m: ORDINALS.get(int(m[1]), number_words(int(m[1])) + 'të'), text)
    text = NUMBER.sub(_number, text.replace('%', ' përqind '))
    text = re.sub(r"[^\w']|_", ' ', text)
    return ' '.join(w for w in (w.strip("'") for w in text.split()) if w)


def loose(text):
    """normalise(), then ë=e and ç=c and no apostrophes."""
    return normalise(text).replace('ë', 'e').replace('ç', 'c').replace("'", '')


def align(ref, hyp):
    """Edit distance path between two lists: [(op, ref item or None, hyp item or None)], op in '=', 's', 'd', 'i'."""
    n, m = len(ref), len(hyp)
    d = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i in range(1, n + 1):
        row, above, r = d[i], d[i - 1], ref[i - 1]
        for j in range(1, m + 1):
            row[j] = min(above[j - 1] + (r != hyp[j - 1]), above[j] + 1, row[j - 1] + 1)
    path, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            path.append(('=' if ref[i - 1] == hyp[j - 1] else 's', ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            path.append(('d', ref[i - 1], None))
            i -= 1
        else:
            path.append(('i', None, hyp[j - 1]))
            j -= 1
    return path[::-1]


def align_long(ref, hyp):
    """The same path as align(), with NumPy, for whole videos."""
    import numpy as np
    ids = {}
    r, h = (np.array([ids.setdefault(w, len(ids)) for w in x], 'int32') for x in (ref, hyp))
    n, m, steps = len(r), len(h), np.arange(len(h) + 1)
    rows = np.zeros((n + 1, m + 1), 'int32')
    rows[0] = steps
    for i in range(1, n + 1):
        row = rows[i - 1] + 1
        row[1:] = np.minimum(row[1:], rows[i - 1][:-1] + (h != r[i - 1]))
        rows[i] = np.minimum.accumulate(row - steps) + steps
    path, i, j = [], n, m
    while i or j:
        if i and j and rows[i, j] == rows[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            i, j = i - 1, j - 1
            path.append(('=' if r[i] == h[j] else 's', i, j))
        elif i and rows[i, j] == rows[i - 1, j] + 1:
            i -= 1
            path.append(('d', i, None))
        else:
            j -= 1
            path.append(('i', None, j))
    return path[::-1]


def distance(a, b):
    """Edit distance only: quick, for long texts (bit-parallel, Myers/Hyyrö)."""
    if len(a) == 0:
        return len(b)
    masks = {}
    for i, x in enumerate(a):
        masks[x] = masks.get(x, 0) | 1 << i
    full, top = (1 << len(a)) - 1, 1 << (len(a) - 1)
    pv, mv, score = full, 0, len(a)
    for x in b:
        eq = masks.get(x, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph, mh = mv | ~(xh | pv) & full, pv & xh
        score += bool(ph & top) - bool(mh & top)
        ph, mh = (ph << 1 | 1) & full, mh << 1 & full
        pv, mv = mh | ~(xv | ph) & full, ph & xv
    return score


def cer(ref, hyp):
    r, h = normalise(ref), normalise(hyp)
    return distance(r, h) / max(1, len(r))


def wer_counts(ref, hyp, how=normalise):
    r, h = how(ref).split(), how(hyp).split()
    return distance(r, h), len(r)
