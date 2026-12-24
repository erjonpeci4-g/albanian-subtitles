import numpy as np

from titra.engine import Word
from titra.timing import STEP, place, stretches


def said(*spans, total=10.):
    v = np.zeros(int(total / STEP))
    for a, b in spans:
        v[round(a / STEP):round(b / STEP)] = .9
    return stretches(v)


def test_word_after_a_pause_waits_for_the_voice():
    words = place([Word('publike', 1., 2., .9), Word('duhet', 2., 4.1, .9), Word('të', 4.1, 4.3, .9)], said((1., 2.), (3.6, 6.)))
    assert abs(words[1].start - 3.6) < .05 and words[2].start >= words[1].start


def test_short_word_placed_wholly_in_the_silence():
    words = place([Word('vlerë', 1., 2., .9), Word('që', 2., 2.95, .9), Word('mund', 2.95, 3.4, .9)], said((1., 2.), (3., 6.)))
    assert abs(words[1].start - 3.) < .05
    assert words[2].start > words[1].start


def test_word_before_a_pause_ends_with_the_voice():
    words = place([Word('fund', 1., 3., .9)], said((1., 1.5)))
    assert words[0].start == 1. and abs(words[0].end - 1.5) < .05


def test_words_in_running_speech_stay():
    words = place([Word('një', 1., 1.2, .9), Word('dy', 1.2, 1.5, .9)], said((.5, 3.)))
    assert [(w.start, w.end) for w in words] == [(1., 1.2), (1.2, 1.5)]


def test_no_speech_found_changes_nothing_but_length():
    assert place([Word('po', 1., 9., .9)], [])[0].start == 1.
