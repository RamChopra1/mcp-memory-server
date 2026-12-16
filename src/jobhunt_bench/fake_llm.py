"""A scripted stand-in for a language model, so the benchmark runs offline.

It is a deterministic *reader*, not a reasoner: it recognises the generator's question
templates, calls ``recall`` the way a tool-using model would (twice for multi-hop
questions), and extracts values from the memories with regexes built from the same
templates. Its accuracy therefore measures how often retrieval put the right memory in
front of it, which is exactly what the ablations compare. When memory holds no usable
statement it answers "I don't know" (it never guesses), so the no-memory baseline is 0.
"""

from __future__ import annotations

import re

from .generator import ATTRIBUTES, MONTHS, MULTIHOP_TEMPLATE, TEMPORAL_TEMPLATE, Attribute
from .llm import Recall

UNKNOWN = "I don't know"


def _template_regex(template: str, **groups: str) -> re.Pattern[str]:
    """Regex for a template where each ``{name}`` is replaced by the given pattern."""
    pattern = re.escape(template)
    for name, sub in groups.items():
        pattern = pattern.replace(re.escape("{" + name + "}"), sub)
    return re.compile(pattern)


_COMPANY = r"([A-Za-z]+)"
_QUESTION_PATTERNS = {name: _template_regex(attr.question, co=_COMPANY) for name, attr in ATTRIBUTES.items()}
_TEMPORAL_PATTERN = _template_regex(TEMPORAL_TEMPLATE, a=_COMPANY, b=_COMPANY)
_PHRASES = {attr.phrase: name for name, attr in ATTRIBUTES.items()}
_MULTIHOP_PATTERN = _template_regex(
    MULTIHOP_TEMPLATE, phrase="(" + "|".join(map(re.escape, _PHRASES)) + ")", person=r"([A-Za-z ]+)"
)


def _extract(attribute: Attribute, company: str, memories: list[str]) -> str | None:
    """Value from the best-ranked memory that states this attribute for this company."""
    templates = [attribute.fact] + ([attribute.update] if attribute.update else [])
    for text in memories:
        for template in templates:
            pattern = _template_regex(template, co=re.escape(company), v=attribute.value_re)
            match = pattern.search(text)
            if match:
                return match.group(1)
    return None


def _date_key(text: str) -> tuple[int, int]:
    month, day = text.split()
    return MONTHS.index(month), int(day)


class FakeModel:
    """Implements :class:`jobhunt_bench.llm.Model` with no network."""

    def answer(self, question: str, recall: Recall) -> str:
        if match := _TEMPORAL_PATTERN.fullmatch(question):
            return self._temporal(match.group(1), match.group(2), recall)
        if match := _MULTIHOP_PATTERN.fullmatch(question):
            return self._multihop(_PHRASES[match.group(1)], match.group(2), recall)
        for name, pattern in _QUESTION_PATTERNS.items():
            if match := pattern.fullmatch(question):
                company = match.group(1)
                value = _extract(ATTRIBUTES[name], company, recall(question))
                return value or UNKNOWN
        return UNKNOWN

    def _temporal(self, a: str, b: str, recall: Recall) -> str:
        dates = {}
        for company in (a, b):
            value = _extract(ATTRIBUTES["interview"], company, recall(f"{company} interview date"))
            if value is None:
                return UNKNOWN
            dates[company] = value
        return min(dates, key=lambda c: _date_key(dates[c]))

    def _multihop(self, attribute: str, person: str, recall: Recall) -> str:
        recruiter = _template_regex(ATTRIBUTES["recruiter"].fact, co=r"([A-Za-z]+)", v=re.escape(person))
        company = next(
            (m.group(1) for text in recall(f"recruiter {person}") if (m := recruiter.search(text))), None
        )
        if company is None:
            return UNKNOWN
        value = _extract(ATTRIBUTES[attribute], company, recall(f"{company} {ATTRIBUTES[attribute].phrase}"))
        return value or UNKNOWN
