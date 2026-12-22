import random
from titra.text import align, align_long, cer, distance, loose, normalise, number_words, wer_counts


def test_numbers():
    assert number_words(21) == 'njëzet e një' and number_words(15) == 'pesëmbëdhjetë'
    assert normalise('Në 2023, 50% e 1.500 vetave') == 'në dy mijë e njëzet e tre pesëdhjetë përqind e një mijë e pesëqind vetave'
    assert normalise('dita e 5-të') == 'dita e pestë' and normalise('2 të rinj') == 'dy të rinj'


def test_spelling_and_tags():
    assert normalise('Ё mirё – “s’ka” [muzikë]') == "ë mirë s'ka"
    assert normalise("t’njoftun kan’ <hesitation>") == "t'njoftun kan"
    assert loose('Çështje e vështirë') == 'ceshtje e veshtire'


def test_error_rates():
    assert wer_counts('një dy tre', 'nje dy') == (2, 3) and wer_counts('një dy tre', 'nje dy', loose) == (1, 3)
    assert cer('mirë', 'mire') == .25
    assert [o for o, *_ in align('a b c'.split(), 'a x c d'.split())] == ['=', 's', '=', 'i']


def test_quick_distance_agrees_with_the_path():
    rnd = random.Random(1)
    for _ in range(300):
        a, b = ([rnd.choice('abc') for _ in range(rnd.randint(0, 90))] for _ in 'xy')
        assert sum(o != '=' for o, *_ in align_long(a, b)) == distance(a, b)
        assert distance(a, b) == sum(o != '=' for o, *_ in align(a, b))
