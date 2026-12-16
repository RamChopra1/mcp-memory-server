"""Synthetic, seeded multi-session job-hunt histories with questions asked later.

A history is a few sessions of short user statements. Most state a fact about one of
several companies (recruiter, deadline, interview date, location, pay); some later
*update* a date; some are distractors (chatter, or mentions of a company that state no
fact). Questions are asked after the last session and come in four types:

``single``    one stated fact that was never updated
``updated``   a date that was changed in a later session (the newest value is correct)
``multihop``  needs two facts: find a company through its recruiter, then ask about it
``temporal``  compare two interview dates to say which company comes first

The text templates live in :data:`ATTRIBUTES` and are shared with the scripted fake model
so it can read what the generator wrote.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal

from pydantic import BaseModel

QuestionType = Literal["single", "updated", "multihop", "temporal"]
QUESTION_TYPES: tuple[str, ...] = ("single", "updated", "multihop", "temporal")

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass(frozen=True)
class Attribute:
    """How one kind of fact is worded in statements and questions.

    Templates use ``{co}`` for the company and ``{v}`` for the value. ``value_re`` has one
    capture group that pulls the value back out of a statement. ``phrase`` names the
    attribute inside multi-hop questions.
    """

    fact: str
    question: str
    value_re: str
    phrase: str
    update: str | None = None


DATE_RE = r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2})"

ATTRIBUTES: dict[str, Attribute] = {
    "deadline": Attribute(
        fact="{co}'s application deadline is {v}.",
        update="Update: the {co} application deadline moved to {v}.",
        question="What is the {co} application deadline?",
        value_re=DATE_RE,
        phrase="application deadline",
    ),
    "interview": Attribute(
        fact="My {co} interview is on {v}.",
        update="The {co} interview was rescheduled to {v}.",
        question="When is my {co} interview?",
        value_re=DATE_RE,
        phrase="interview date",
    ),
    "recruiter": Attribute(
        fact="My recruiter at {co} is {v}.",
        question="Who is my recruiter at {co}?",
        value_re=r"([A-Z][a-z]+ [A-Z][a-z]+)",
        phrase="recruiter",
    ),
    "location": Attribute(
        fact="The {co} role is based in {v}.",
        question="Where is the {co} role based?",
        value_re=r"([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?)",
        phrase="office location",
    ),
    "salary": Attribute(
        fact="The {co} role pays {v}.",
        question="What does the {co} role pay?",
        value_re=r"(\$\d+k)",
        phrase="salary",
    ),
}
DATE_ATTRIBUTES = ("deadline", "interview")
TEMPORAL_TEMPLATE = "Which interview is earlier, {a} or {b}?"
MULTIHOP_TEMPLATE = "What is the {phrase} at the company where {person} is my recruiter?"

_COMPANY_PREFIX = [
    "Blue",
    "Nova",
    "Quant",
    "Terra",
    "Lumen",
    "Apex",
    "Orbit",
    "Vivid",
    "Stride",
    "Cobalt",
    "Ember",
    "Flux",
    "Helix",
    "Ionic",
    "Juno",
]
_COMPANY_SUFFIX = [
    "wave",
    "forge",
    "loop",
    "mind",
    "stack",
    "grid",
    "path",
    "works",
    "lab",
    "ly",
    "ware",
    "bit",
]
_FIRST = [
    "Priya",
    "Marcus",
    "Elena",
    "Tariq",
    "Hannah",
    "Diego",
    "Mei",
    "Oliver",
    "Fatima",
    "Jonas",
    "Aisha",
    "Lucas",
    "Sofia",
    "Kenji",
    "Noah",
    "Zara",
]
_LAST = [
    "Nair",
    "Okafor",
    "Lindqvist",
    "Haddad",
    "Moreau",
    "Tanaka",
    "Novak",
    "Reyes",
    "Banerjee",
    "Kowalski",
    "Adeyemi",
    "Fischer",
    "Costa",
    "Ivanov",
]
_CITIES = [
    "Toronto",
    "Austin",
    "Seattle",
    "Berlin",
    "Boston",
    "Denver",
    "Montreal",
    "New York",
    "Vancouver",
    "Chicago",
]
_CHATTER = [
    "Spent the evening polishing my resume.",
    "I need to practice more system design questions.",
    "Feeling a bit nervous about the whole process.",
    "Went for a long walk to clear my head.",
    "Read a good article about retrieval and agents.",
    "My laptop battery is dying, need a new one.",
    "Thinking about taking a short course on distributed systems.",
    "Had a call with my sister about moving cities.",
]
_MENTIONS = [
    "I should email {co} about my application.",
    "A friend told me {co} has a great engineering blog.",
    "Need to research {co} before the next step.",
]


class Utterance(BaseModel):
    id: str
    text: str
    kind: Literal["fact", "update", "mention", "chatter"]


class Session(BaseModel):
    date: str
    utterances: list[Utterance]


class Question(BaseModel):
    id: str
    type: QuestionType
    question: str
    answer: str
    gold: list[str]  # utterance ids that must be retrieved to answer


class History(BaseModel):
    id: str
    sessions: list[Session]
    question_date: str
    questions: list[Question]


class Dataset(BaseModel):
    seed: int
    histories: list[History]


def generate(n: int, seed: int, companies_per_history: int = 6, sessions_per_history: int = 6) -> Dataset:
    """Make ``n`` independent histories. The same ``(n, seed)`` always gives the same dataset."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 2 <= companies_per_history <= 12:
        raise ValueError("companies_per_history must be between 2 and 12")
    if sessions_per_history < 2:
        raise ValueError("sessions_per_history must be at least 2")
    histories = [
        _generate_history(
            random.Random(f"{seed}/{i}"), f"h{i:04d}", companies_per_history, sessions_per_history
        )
        for i in range(n)
    ]
    return Dataset(seed=seed, histories=histories)


def _generate_history(rng: random.Random, history_id: str, n_companies: int, n_sessions: int) -> History:
    companies = rng.sample([p + s for p in _COMPANY_PREFIX for s in _COMPANY_SUFFIX], n_companies)
    people = rng.sample([f"{f} {last}" for f in _FIRST for last in _LAST], n_companies)
    # Distinct dates (Nov 1 - Dec 27, one year) so date comparisons are unambiguous. Each
    # company needs at most four: deadline and interview, each possibly updated.
    free_days = rng.sample(range(305, 362), 4 * n_companies)
    day_pool = iter(free_days)

    def day() -> str:
        d = date(2026, 1, 1) + timedelta(days=next(day_pool))
        return f"{MONTHS[d.month - 1]} {d.day}"

    session_dates = [date(2026, 9, 1) + timedelta(days=9 * i) for i in range(n_sessions)]
    slots: list[list[Utterance]] = [[] for _ in range(n_sessions)]
    counter = 0

    def say(session_index: int, text: str, kind: Literal["fact", "update", "mention", "chatter"]) -> str:
        nonlocal counter
        utt = Utterance(id=f"{history_id}-u{counter:03d}", text=text, kind=kind)
        counter += 1
        slots[session_index].append(utt)
        return utt.id

    # current[(company, attribute)] = (value, id of the utterance that holds the newest value)
    current: dict[tuple[str, str], tuple[str, str]] = {}
    updated: list[tuple[str, str]] = []
    for company, person in zip(companies, people, strict=True):
        values = {
            "deadline": day(),
            "interview": day(),
            "recruiter": person,
            "location": rng.choice(_CITIES),
            "salary": f"${rng.randrange(90, 181, 5)}k",
        }
        for name, value in values.items():
            first = rng.randrange(0, n_sessions - 1)
            fact_id = say(first, ATTRIBUTES[name].fact.format(co=company, v=value), "fact")
            current[company, name] = (value, fact_id)
            if name in DATE_ATTRIBUTES and rng.random() < 0.4:
                new_value = day()
                later = rng.randrange(first + 1, n_sessions)
                update_template = ATTRIBUTES[name].update or ""
                update_id = say(later, update_template.format(co=company, v=new_value), "update")
                current[company, name] = (new_value, update_id)
                updated.append((company, name))
        for _ in range(2):
            say(rng.randrange(n_sessions), rng.choice(_MENTIONS).format(co=company), "mention")
    for session_index in range(n_sessions):
        for text in rng.sample(_CHATTER, 2):
            say(session_index, text, "chatter")
    for utterances in slots:
        rng.shuffle(utterances)
    sessions = [
        Session(date=d.isoformat(), utterances=utts) for d, utts in zip(session_dates, slots, strict=True)
    ]

    questions = _make_questions(rng, history_id, companies, people, current, updated)
    return History(
        id=history_id,
        sessions=sessions,
        question_date=(session_dates[-1] + timedelta(days=7)).isoformat(),
        questions=questions,
    )


def _make_questions(
    rng: random.Random,
    history_id: str,
    companies: list[str],
    people: list[str],
    current: dict[tuple[str, str], tuple[str, str]],
    updated: list[tuple[str, str]],
) -> list[Question]:
    questions: list[Question] = []

    def add(qtype: QuestionType, text: str, answer: str, gold: list[str]) -> None:
        questions.append(
            Question(
                id=f"{history_id}-q{len(questions):02d}", type=qtype, question=text, answer=answer, gold=gold
            )
        )

    def simple(company: str, name: str, qtype: QuestionType) -> None:
        value, utt_id = current[company, name]
        add(qtype, ATTRIBUTES[name].question.format(co=company), value, [utt_id])

    untouched = [(c, a) for c in companies for a in ATTRIBUTES if (c, a) not in updated]
    for company, name in rng.sample(untouched, 3):
        simple(company, name, "single")
    for company, name in rng.sample(updated, min(2, len(updated))):
        simple(company, name, "updated")

    recruiter_of = dict(zip(companies, people, strict=True))
    for company in rng.sample(companies, 2):
        name = rng.choice(["deadline", "interview", "location", "salary"])
        value, utt_id = current[company, name]
        recruiter_utt = current[company, "recruiter"][1]
        text = MULTIHOP_TEMPLATE.format(phrase=ATTRIBUTES[name].phrase, person=recruiter_of[company])
        add("multihop", text, value, [recruiter_utt, utt_id])

    for a, b in (rng.sample(companies, 2) for _ in range(2)):
        order = sorted((a, b), key=lambda c: _day_of_year(current[c, "interview"][0]))
        gold = [current[a, "interview"][1], current[b, "interview"][1]]
        add("temporal", TEMPORAL_TEMPLATE.format(a=a, b=b), order[0], gold)
    return questions


def _day_of_year(text: str) -> tuple[int, int]:
    month, day = text.split()
    return MONTHS.index(month), int(day)


def session_datetime(day: str, index: int) -> datetime:
    """Timestamp for the ``index``-th utterance of a session dated ``day`` (keeps order stable)."""
    return datetime.fromisoformat(day).replace(hour=12, tzinfo=UTC) + timedelta(minutes=index)
