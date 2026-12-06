"""Programmatic noise for request text: typos, casual casing, OCR damage.

Rules that keep the labels trustworthy:
- typos and casing never touch a token that contains a digit or looks like a
  code (C10412, T0000123, WID-1042, W01, PO-88231), and typos never touch a
  capitalised word (company names), so the facts needed to build the
  correct call always survive;
- OCR damage to numbers is applied only by the scenario builders that are
  designed around it, where the true value stays recoverable.
"""

from __future__ import annotations

import random
import re

_WORD = re.compile(r"[A-Za-z]+")
_CODE_LIKE = re.compile(r"^[A-Z0-9]{2,}$")

# Classic OCR confusions between digits and letters.
OCR_DIGIT_TO_LETTER = {"0": "O", "1": "l", "5": "S", "8": "B"}


def _is_plain_word(token: str) -> bool:
    # all-lowercase only: capitalised words may be company names, which an
    # agent needs intact to look the account up
    return len(token) >= 5 and token.islower()


def add_typos(text: str, rng: random.Random, rate: float = 0.06) -> str:
    """Swap or drop a letter in a small share of ordinary words."""

    def maybe_break(match: re.Match) -> str:
        word = match.group(0)
        # leave words alone when glued to digits or codes, e.g. the PO in PO-88231
        before = text[match.start() - 1] if match.start() > 0 else " "
        after = text[match.end()] if match.end() < len(text) else " "
        if before.isdigit() or after.isdigit() or before in "-_@./$" or after in "-_@./":
            return word
        if not _is_plain_word(word) or rng.random() > rate:
            return word
        spot = rng.randrange(1, len(word) - 2)
        if rng.random() < 0.5:
            return word[:spot] + word[spot + 1] + word[spot] + word[spot + 2:]
        return word[:spot] + word[spot + 1:]

    return _WORD.sub(maybe_break, text)


def casual_lowercase(text: str) -> str:
    """Lowercase ordinary words the way people type in chat; codes keep their case."""

    def lower_if_plain(match: re.Match) -> str:
        word = match.group(0)
        before = text[match.start() - 1] if match.start() > 0 else " "
        after = text[match.end()] if match.end() < len(text) else " "
        if before.isdigit() or after.isdigit() or before == "-" or after == "-" or _CODE_LIKE.match(word):
            return word
        return word.lower()

    return _WORD.sub(lower_if_plain, text)


def ocr_damage_number(number_text: str, rng: random.Random, max_swaps: int = 2) -> str:
    """Replace up to `max_swaps` digits with their OCR look-alike letters.

    The damage is reversible (O->0, l->1, S->5, B->8), so a careful reader can
    still recover the true number. Returns the text unchanged if no digit in
    it has a look-alike.
    """
    positions = [i for i, ch in enumerate(number_text) if ch in OCR_DIGIT_TO_LETTER]
    rng.shuffle(positions)
    chars = list(number_text)
    for i in positions[:max_swaps]:
        chars[i] = OCR_DIGIT_TO_LETTER[chars[i]]
    return "".join(chars)


def ocr_smudge_words(text: str, rng: random.Random, rate: float = 0.04) -> str:
    """Light OCR artifacts in ordinary words: 'rn' read as 'm', stray spaces."""

    def smudge(match: re.Match) -> str:
        word = match.group(0)
        before = text[match.start() - 1] if match.start() > 0 else " "
        after = text[match.end()] if match.end() < len(text) else " "
        if before.isdigit() or after.isdigit() or before == "-" or after == "-":
            return word
        if not _is_plain_word(word) or rng.random() > rate:
            return word
        if "rn" in word:
            return word.replace("rn", "m", 1)
        spot = rng.randrange(1, len(word) - 1)
        return word[:spot] + " " + word[spot:]

    return _WORD.sub(smudge, text)
