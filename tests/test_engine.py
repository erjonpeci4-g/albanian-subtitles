from titra.engine import Options, looping, windows
from titra.media import RATE


def sec(*pairs):
    return [(int(a * RATE), int(b * RATE)) for a, b in pairs]


def test_windows_cover_all_speech_and_stay_short():
    pieces = sec(*[(i * 4, i * 4 + 3.5) for i in range(40)], (300, 303))
    out = windows(pieces, Options())
    assert all(b - a <= 28 * RATE for a, b in out)
    assert all(any(a <= p and q <= b for a, b in out) for p, q in pieces)
    assert out[-1] == pieces[-1] and all(x[1] <= y[0] for x, y in zip(out, out[1:]))


def test_windows_cut_at_the_wide_pause():
    out = windows(sec((0, 10), (10.4, 20), (21.4, 26), (26.4, 40)), Options())
    assert out[0] == sec((0, 20))[0]


def test_looping():
    assert looping('po po po po po po po po po po po po po po po po po po po po po po po po', 5)
    assert looping('faleminderit ' * 12, 20) and not looping('Sot në Prishtinë u mbajt një takim për arsimin.', 4)
    assert looping('fjalë të ndryshme ' * 3 + 'që nuk mund të thuhen kaq shpejt nga askush në botë sot', 1)
