"""The two functions that read a deck line by line take a short way for lines without
quotes, since a field's grid has hundreds of thousands. Both ways must agree."""
import random

from builder.deck import scan_record_state, strip_comment


def _comment(line):
    quote = None
    for i, ch in enumerate(line):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif line.startswith("--", i):
            return line[:i]
    return line


def _open(line, is_open):
    quote, token = None, False
    for ch in line:
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote, token = ch, True
        elif ch == "/":
            return False
        elif not ch.isspace():
            token = True
    return token or is_open


def test_the_short_way_and_the_long_way_agree():
    rng = random.Random(7)
    known = ["", " ", "/", " / x", "-- c", "1*0.2 -- a/b", "'A--B' 1 /", "\"/\"", "a'", "- -", "---", "\x0b", "3 4 /'"]
    lines = known + ["".join(rng.choice(" \t-/'\"a1.\x85\xa0") for _ in range(rng.randrange(12))) for _ in range(20_000)]
    for line in lines:
        assert strip_comment(line) == _comment(line), repr(line)
        for before in (True, False):
            assert scan_record_state(line, before) == _open(line, before), repr(line)
