"""An offline stand-in for the LLM fact extractor, built from the generator's templates.

Like :mod:`fake_llm` it is a deterministic reader, not a reasoner. Rules are plain data:

* Absolute rules come from :data:`generator.ATTRIBUTES` (``fact``, ``update`` and the hard-mode
  ``update_variants``), so any template the generator learns is covered automatically.
* Relative rules come from :data:`generator.RELATIVE_UPDATES` ("Acme pushed the application
  deadline back a week"). They need the ``known`` facts to turn the offset into a date.

Text that no rule recognises yields no facts, as a real extractor would for chit-chat.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

from jobhunt_mcp.extract import Fact

from .generator import ATTRIBUTES, MONTHS, RELATIVE_UPDATES

_CO = r"(?P<co>[A-Z][A-Za-z]+)"
_REFERENCE_YEAR = 2026  # the generator's calendar year; dates carry no year in the text

_WORD_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                 "seven": 7, "eight": 8, "nine": 9, "ten": 10}  # fmt: skip
_AMOUNT = r"(?P<amt>(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)(?: (?:day|week)s?)?)"


def _amount_days(amount: str) -> int | None:
    """'a week' -> 7, 'two weeks' -> 14, 'three days' -> 3, bare 'three' -> 3 (days)."""
    parts = amount.split()
    count = _WORD_NUMBERS.get(parts[0]) or (int(parts[0]) if parts[0].isdigit() else None)
    if count is None:
        return None
    unit = parts[1] if len(parts) > 1 else "day"
    return count * (7 if unit.startswith("week") else 1)


def _template_rule(template: str, **groups: str) -> re.Pattern[str]:
    pattern = re.escape(template)
    for name, sub in groups.items():
        pattern = pattern.replace(re.escape("{" + name + "}"), sub)
    return re.compile(pattern)


def _absolute_rules() -> list[tuple[str, re.Pattern[str]]]:
    """One rule per statement template: v1 facts and updates plus the hard-mode update variants."""
    rules = []
    for key, attribute in ATTRIBUTES.items():
        templates = [attribute.fact, attribute.update, *attribute.update_variants]
        for template in filter(None, templates):
            rules.append((key, _template_rule(template, co=_CO, v=f"(?P<v>{attribute.value_re})")))
    return rules


def _relative_rules() -> list[tuple[str, int, re.Pattern[str]]]:
    """(attribute key, sign, regex) for every relative-update template the generator can write."""
    return [
        (key, update.sign, _template_rule(update.template, co=_CO, amt=_AMOUNT))
        for key, updates in RELATIVE_UPDATES.items()
        for update in updates
    ]


def _parse_date(text: str) -> date | None:
    match = re.fullmatch(r"([A-Z][a-z]{2}) (\d{1,2})", text.strip())
    if not match or match[1] not in MONTHS:
        return None
    try:
        return date(_REFERENCE_YEAR, MONTHS.index(match[1]) + 1, int(match[2]))
    except ValueError:
        return None


def _shift(value: str, days: int) -> str | None:
    start = _parse_date(value)
    if start is None:
        return None
    moved = start + timedelta(days=days)
    return f"{MONTHS[moved.month - 1]} {moved.day}"


class FakeExtractor:
    """Implements :class:`jobhunt_mcp.extract.Extractor` with regexes and no network."""

    def __init__(self) -> None:
        self._absolute = _absolute_rules()
        self._relative = _relative_rules()

    def extract(self, text: str, known: list[Fact]) -> list[Fact]:
        for key, sign, rule in self._relative:
            if match := rule.search(text):
                return self._resolve(key, sign, match, known)
        facts = []
        for key, rule in self._absolute:
            if match := rule.search(text):
                facts.append(Fact(entity=match["co"], attribute=ATTRIBUTES[key].phrase, value=match["v"]))
        return facts

    @staticmethod
    def _resolve(key: str, sign: int, match: re.Match[str], known: list[Fact]) -> list[Fact]:
        attribute = ATTRIBUTES[key].phrase
        entity = match["co"].lower()
        current = [f for f in known if f.entity == entity and f.attribute == attribute]
        days = _amount_days(match["amt"])
        if not current or days is None:
            return []  # nothing to offset from
        value = _shift(current[-1].value, sign * days)
        return [Fact(entity=entity, attribute=attribute, value=value)] if value else []
