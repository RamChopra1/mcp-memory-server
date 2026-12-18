"""Check extracted facts against the note they came from, and do relative date math in code.

The first real run (llama3.1 8B as extractor) showed two failure modes:

- **Invented facts.** For a note with no facts ("Need to research Orbitpath before the next step")
  the model listed a full set of Orbitpath facts, partly copied from other companies and partly
  made up. Those facts then superseded the real notes, so the right answer disappeared.
- **Bad date math.** "The Fluxly interview got moved up four days" became Jun 5 instead of Jun 7,
  and some values came back unresolved ("two days earlier than May 29").

So the model only proposes facts. A fact is kept when its entity is named in the note and its
value is in the note. A relative change ("pushed back a week") is computed here, from the
known value, instead of trusting the model's arithmetic.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

from .extract import Fact

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_WORD_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                 "seven": 7, "eight": 8, "nine": 9, "ten": 10}  # fmt: skip
_AMOUNT = re.compile(
    r"\b(?P<n>a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:more\s+)?(?P<unit>day|week)s?\b"
)
_EARLIER = re.compile(r"\b(up|earlier|sooner|forward)\b")
_LATER = re.compile(r"\b(back|out|later|more|extended|delayed|postponed)\b")
_DATE = re.compile(r"\b(" + "|".join(MONTHS) + r")[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b")
_UNRESOLVED = re.compile(r"\b(than|same as|before|after|earlier|later|sooner)\b")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace(",", ""))


def _parse_date(value: str, year: int) -> date | None:
    match = _DATE.search(value.lower())
    if not match:
        return None
    try:
        return date(year, MONTHS.index(match[1]) + 1, int(match[2]))
    except ValueError:
        return None


def _format_date(day: date) -> str:
    return f"{MONTHS[day.month - 1].capitalize()} {day.day}"


def relative_shift(text: str) -> int | None:
    """Days a note moves a date by: +7 for "pushed back a week", -4 for "moved up four days"."""
    lowered = text.lower()
    amount = _AMOUNT.search(lowered)
    if not amount:
        return None
    n = _WORD_NUMBERS.get(amount["n"]) or int(amount["n"])
    days = n * (7 if amount["unit"] == "week" else 1)
    if _EARLIER.search(lowered):
        return -days
    if _LATER.search(lowered):
        return days
    return None


def _value_in_text(value: str, words: set[str]) -> bool:
    """Every word of the value appears in the note ("Dec 9" matches "December 9th")."""
    tokens = _words(value)
    if not tokens:
        return False
    for token in tokens:
        if token.isdigit():
            ok = token in words or any(re.fullmatch(token + r"(st|nd|rd|th)", w) for w in words)
        elif token[:3] in MONTHS:
            ok = any(w[:3] == token[:3] for w in words)
        else:
            ok = token in words
        if not ok:
            return False
    return True


def ground(text: str, facts: list[Fact], known: list[Fact], year: int | None = None) -> list[Fact]:
    """The facts that the note supports, with relative date changes computed from ``known``."""
    year = year or date.today().year
    words = set(_words(text))
    shift = relative_shift(text)
    kept: list[Fact] = []
    for fact in facts:
        if not set(_words(fact.entity)) <= words:
            continue  # the note does not name this entity
        if shift is not None:
            base = _base_fact(fact, known, year)
            if base is not None:
                old = _parse_date(base.value, year)
                assert old is not None
                new = _format_date(old + timedelta(days=shift))
                kept.append(Fact(entity=base.entity, attribute=base.attribute, value=new))
                continue
        if _UNRESOLVED.search(fact.value.lower()) or not _value_in_text(fact.value, words):
            continue  # invented, copied from another note, or left unresolved
        kept.append(fact)
    return kept


def _base_fact(fact: Fact, known: list[Fact], year: int) -> Fact | None:
    """The known date fact that a relative change to ``fact`` starts from."""
    dated = [k for k in known if k.entity == fact.entity and _parse_date(k.value, year)]
    same = [k for k in dated if k.attribute == fact.attribute]
    if same:
        return same[-1]
    # The model may word the attribute differently ("deadline" vs "application deadline").
    fact_words = set(_words(fact.attribute))
    close = [k for k in dated if fact_words & set(_words(k.attribute)) - {"date"}]
    return close[-1] if len(close) == 1 else None
