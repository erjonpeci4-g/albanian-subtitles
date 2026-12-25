from titra.language import places, verdict
from titra.media import RATE


def test_english_is_refused_and_albanian_is_not():
    assert verdict([{'en': .99, 'sq': 0}] * 3) == 'en'
    assert verdict([{'sq': .7, 'ro': .2}] * 3) is None


def test_doubt_is_not_a_refusal():
    assert verdict([{'bg': .6, 'sq': .1}] * 2) is None                    # a dialect it is not sure about
    assert verdict([{'bg': .9, 'sq': .02}]) is None                       # one short stretch needs more
    assert verdict([{'en': .99, 'sq': 0}] * 4 + [{'sq': .9}]) is None     # partly Albanian
    assert verdict([]) is None


def test_places_are_spread_over_the_video():
    found = places([(i * 10 * RATE, (i * 10 + 8) * RATE) for i in range(60)])
    assert len(found) == 5 and found[0][0][0] < 120 * RATE and found[-1][0][0] >= 480 * RATE
