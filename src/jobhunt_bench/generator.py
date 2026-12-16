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
    # hard-mode wordings (see module docstring); the v1 wording above is never in these
    question_variants: tuple[str, ...] = ()
    update_variants: tuple[str, ...] = ()  # absolute updates without the v1 cue words


DATE_RE = r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2})"

ATTRIBUTES: dict[str, Attribute] = {
    "deadline": Attribute(
        fact="{co}'s application deadline is {v}.",
        update="Update: the {co} application deadline moved to {v}.",
        question="What is the {co} application deadline?",
        value_re=DATE_RE,
        phrase="application deadline",
        question_variants=(
            "When is the application deadline for {co}?",
            "By what date do I need to apply to {co}?",
            "When does the {co} application close?",
        ),
        update_variants=(
            "Good news, {co} extended the application deadline to {v}.",
            "Apparently the {co} application cutoff is now {v}.",
            "Turns out the {co} application deadline is actually {v}.",
        ),
    ),
    "interview": Attribute(
        fact="My {co} interview is on {v}.",
        update="The {co} interview was rescheduled to {v}.",
        question="When is my {co} interview?",
        value_re=DATE_RE,
        phrase="interview date",
        question_variants=(
            "What day is my interview with {co}?",
            "When am I interviewing at {co}?",
            "On what date is the {co} interview?",
        ),
        update_variants=(
            "{co} emailed: my interview is now {v}.",
            "The {co} interview has been set for {v} instead.",
            "Turns out my {co} interview is actually on {v}.",
        ),
    ),
    "recruiter": Attribute(
        fact="My recruiter at {co} is {v}.",
        question="Who is my recruiter at {co}?",
        value_re=r"([A-Z][a-z]+ [A-Z][a-z]+)",
        phrase="recruiter",
        question_variants=(
            "Who is my contact in recruiting at {co}?",
            "Who is the {co} recruiter I am working with?",
            "Which recruiter handles my {co} application?",
        ),
    ),
    "location": Attribute(
        fact="The {co} role is based in {v}.",
        question="Where is the {co} role based?",
        value_re=r"([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?)",
        phrase="office location",
        question_variants=(
            "Which city is the {co} role in?",
            "Where would I be working at {co}?",
            "In what city is the {co} job located?",
        ),
    ),
    "salary": Attribute(
        fact="The {co} role pays {v}.",
        question="What does the {co} role pay?",
        value_re=r"(\$\d+k)",
        phrase="salary",
        question_variants=(
            "How much does the {co} job pay?",
            "What is the {co} salary?",
            "What compensation did {co} quote me?",
        ),
    ),
}
DATE_ATTRIBUTES = ("deadline", "interview")
TEMPORAL_TEMPLATE = "Which interview is earlier, {a} or {b}?"
MULTIHOP_TEMPLATE = "What is the {phrase} at the company where {person} is my recruiter?"
TEMPORAL_VARIANTS = (
    "Which comes first, my {a} interview or my {b} interview?",
    "Do I interview with {a} or {b} first?",
)
MULTIHOP_VARIANTS = (
    "{person} is my recruiter at one company; what is that company's {phrase}?",
    "For the company whose recruiter is {person}, what is the {phrase}?",
)


@dataclass(frozen=True)
class RelativeUpdate:
    """An update worded relative to the old date. ``sign`` is +1 (later) or -1 (earlier).

    ``style`` picks how the amount is spelled: ``dur`` gives "a day" / "two days" / "a week",
    ``num`` gives just the number word ("three" for "gave me three more days").
    """

    template: str
    sign: int
    style: Literal["dur", "num"]
    amounts: tuple[int, ...]


_DUR_AMOUNTS = (1, 2, 3, 4, 5, 7, 10, 14)
_NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 10: "ten"}
RELATIVE_UPDATES: dict[str, tuple[RelativeUpdate, ...]] = {
    "deadline": (
        RelativeUpdate("{co} pushed the application deadline back {amt}.", 1, "dur", _DUR_AMOUNTS),
        RelativeUpdate("The {co} application deadline got pushed out by {amt}.", 1, "dur", _DUR_AMOUNTS),
        RelativeUpdate("{co} gave me {amt} more days on the deadline.", 1, "num", (2, 3, 4, 5, 6)),
        RelativeUpdate("{co} moved the application deadline up {amt}.", -1, "dur", _DUR_AMOUNTS),
        RelativeUpdate("The {co} application window now closes {amt} earlier.", -1, "dur", _DUR_AMOUNTS),
    ),
    "interview": (
        RelativeUpdate("The {co} interview got moved up {amt}.", -1, "dur", _DUR_AMOUNTS),
        RelativeUpdate("The {co} interview got pushed back {amt}.", 1, "dur", _DUR_AMOUNTS),
        RelativeUpdate("{co} bumped my interview {amt} later.", 1, "dur", _DUR_AMOUNTS),
        RelativeUpdate("{co} wants to see me {amt} sooner than planned.", -1, "dur", _DUR_AMOUNTS),
    ),
}


def _amount(update: RelativeUpdate, days: int) -> str:
    if update.style == "num":
        return _NUM_WORDS[days]
    return {1: "a day", 7: "a week", 14: "two weeks"}.get(days) or f"{_NUM_WORDS[days]} days"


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


# Larger pools used only when a history asks for more chatter / mentions than the v1 pools hold
# (``--long``), so the default dataset keeps drawing from the v1 lists exactly as before.
_CHATTER_OPENERS = [
    "Today I",
    "This week I",
    "Last night I",
    "This morning I",
    "On the train I",
    "Over the weekend I",
    "During lunch I",
    "Yesterday I",
    "After the gym I",
    "Before bed I",
]
_CHATTER_TOPICS = [
    "reworked a few bullet points on my resume.",
    "solved two easy graph problems.",
    "watched a talk about database indexes.",
    "tidied my portfolio site.",
    "skimmed a thread about salary negotiation.",
    "caught up with an old coworker.",
    "wrote notes on what I want from my next team.",
    "reorganised my bookmarks.",
    "practised explaining a past project out loud.",
    "tried a new coffee place and worked there for an hour.",
    "read two chapters of a book on distributed systems.",
    "updated my profile photo.",
    "wondered whether to learn Rust.",
]
_EXTRA_CHATTER = [f"{a} {t}" for a in _CHATTER_OPENERS for t in _CHATTER_TOPICS]
_EXTRA_MENTIONS = [
    "Saw a post from {co} about their new office.",
    "Someone on a forum was asking about {co}.",
    "I keep seeing {co} job ads while browsing.",
    "{co} popped up in my newsletter today.",
    "Wondering what the culture at {co} is like.",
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
    subtype: Literal["relative", "absolute"] | None = None  # `updated` questions in hard data


class History(BaseModel):
    id: str
    sessions: list[Session]
    question_date: str
    questions: list[Question]


Split = Literal["dev", "test"]
Difficulty = Literal["easy", "hard"]

LONG_COMPANIES = 20
LONG_SESSIONS = 12
LONG_MENTIONS = 6
LONG_CHATTER = 25


class Dataset(BaseModel):
    seed: int
    split: Split = "dev"
    difficulty: Difficulty = "easy"
    long: bool = False
    histories: list[History]


def generate(
    n: int,
    seed: int,
    companies_per_history: int | None = None,
    sessions_per_history: int | None = None,
    *,
    split: Split = "dev",
    difficulty: Difficulty = "easy",
    long: bool = False,
    mentions_per_company: int | None = None,
    chatter_per_session: int | None = None,
) -> Dataset:
    """Make ``n`` independent histories. The same arguments always give the same dataset.

    ``split="test"`` draws from a seed stream that can never coincide with the dev one
    (its per-history seed strings start with ``test/``), so the same ``seed`` gives
    different, non-overlapping histories. ``long`` raises the defaults to 20 companies,
    12 sessions, 6 mentions per company and 25 chatter lines per session (500+ statements).
    With the defaults (dev, easy, not long) the output is identical to v1.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if split not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    if difficulty not in ("easy", "hard"):
        raise ValueError("difficulty must be 'easy' or 'hard'")
    companies = companies_per_history or (LONG_COMPANIES if long else 6)
    sessions = sessions_per_history or (LONG_SESSIONS if long else 6)
    mentions = mentions_per_company or (LONG_MENTIONS if long else 2)
    chatter = chatter_per_session or (LONG_CHATTER if long else 2)
    if not 2 <= companies <= 30:
        raise ValueError("companies_per_history must be between 2 and 30")
    if sessions < 2:
        raise ValueError("sessions_per_history must be at least 2")
    if mentions < 0 or chatter < 0:
        raise ValueError("mentions_per_company and chatter_per_session must not be negative")
    prefix = "" if split == "dev" else "test/"
    config = _Config(companies, sessions, mentions, chatter, difficulty == "hard")
    histories = [
        _generate_history(random.Random(f"{prefix}{seed}/{i}"), f"h{i:04d}", config) for i in range(n)
    ]
    return Dataset(seed=seed, split=split, difficulty=difficulty, long=long, histories=histories)


@dataclass(frozen=True)
class _Config:
    n_companies: int
    n_sessions: int
    mentions: int
    chatter: int
    hard: bool


def _day_name(d: date) -> str:
    return f"{MONTHS[d.month - 1]} {d.day}"


def _parse_day(text: str) -> date:
    month, day = text.split()
    return date(2026, MONTHS.index(month) + 1, int(day))


def _generate_history(rng: random.Random, history_id: str, config: _Config) -> History:
    n_companies, n_sessions, hard = config.n_companies, config.n_sessions, config.hard
    companies = rng.sample([p + s for p in _COMPANY_PREFIX for s in _COMPANY_SUFFIX], n_companies)
    people = rng.sample([f"{f} {last}" for f in _FIRST for last in _LAST], n_companies)
    # Distinct dates (Nov 1 - Dec 27, one year) so date comparisons are unambiguous. Each
    # company needs at most four: deadline and interview, each possibly updated. Bigger or
    # hard histories draw from a wider window (and hard ones skip dates a relative update
    # already produced).
    if hard or 4 * n_companies > 57:
        free_days = rng.sample(range(120, 362), 242 if hard else 4 * n_companies)
    else:
        free_days = rng.sample(range(305, 362), 4 * n_companies)
    day_pool = iter(free_days)
    taken: set[date] = set()

    def day() -> str:
        while True:
            d = date(2026, 1, 1) + timedelta(days=next(day_pool))
            if d not in taken:
                taken.add(d)
                return _day_name(d)

    session_dates = [date(2026, 9, 1) + timedelta(days=9 * i) for i in range(n_sessions)]
    slots: list[list[Utterance]] = [[] for _ in range(n_sessions)]
    counter = 0

    def say(session_index: int, text: str, kind: Literal["fact", "update", "mention", "chatter"]) -> str:
        nonlocal counter
        utt = Utterance(id=f"{history_id}-u{counter:03d}", text=text, kind=kind)
        counter += 1
        slots[session_index].append(utt)
        return utt.id

    def relative_update(name: str, old_value: str) -> tuple[str, str] | None:
        """(statement template with {co}, new value) or None if no free date was found."""
        old = _parse_day(old_value)
        for _ in range(20):
            option = rng.choice(RELATIVE_UPDATES[name])
            days = rng.choice(option.amounts)
            new = old + timedelta(days=option.sign * days)
            if new in taken or new.year != 2026:
                continue
            taken.add(new)
            return option.template.replace("{amt}", _amount(option, days)), _day_name(new)
        return None

    # current[(company, attribute)] = (value, id of the utterance that holds the newest value)
    current: dict[tuple[str, str], tuple[str, str]] = {}
    # ids needed to answer: the fact, plus the update (both, when the update is relative)
    gold_ids: dict[tuple[str, str], list[str]] = {}
    updated: list[tuple[str, str]] = []
    update_kind: dict[tuple[str, str], Literal["relative", "absolute"]] = {}
    mention_pool = _MENTIONS if config.mentions <= 2 else _MENTIONS + _EXTRA_MENTIONS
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
            gold_ids[company, name] = [fact_id]
            if name in DATE_ATTRIBUTES and rng.random() < (0.5 if hard else 0.4):
                later = rng.randrange(first + 1, n_sessions)
                attr = ATTRIBUTES[name]
                if hard:
                    rel = relative_update(name, value) if rng.random() < 0.6 else None
                    if rel is not None:
                        template, new_value = rel
                        text, kind = template.format(co=company), "relative"
                    else:
                        new_value = day()
                        text = rng.choice(attr.update_variants).format(co=company, v=new_value)
                        kind = "absolute"
                    update_id = say(later, text, "update")
                    update_kind[company, name] = kind
                    gold_ids[company, name] = [fact_id, update_id] if kind == "relative" else [update_id]
                else:
                    new_value = day()
                    update_template = attr.update or ""
                    update_id = say(later, update_template.format(co=company, v=new_value), "update")
                    gold_ids[company, name] = [update_id]
                current[company, name] = (new_value, update_id)
                updated.append((company, name))
        for _ in range(config.mentions):
            say(rng.randrange(n_sessions), rng.choice(mention_pool).format(co=company), "mention")
    chatter_pool = _CHATTER if config.chatter <= len(_CHATTER) else _CHATTER + _EXTRA_CHATTER
    for session_index in range(n_sessions):
        for text in rng.sample(chatter_pool, config.chatter):
            say(session_index, text, "chatter")
    for utterances in slots:
        rng.shuffle(utterances)
    sessions = [
        Session(date=d.isoformat(), utterances=utts) for d, utts in zip(session_dates, slots, strict=True)
    ]

    questions = _make_questions(
        rng, history_id, companies, people, current, gold_ids, updated, update_kind, hard
    )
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
    gold_ids: dict[tuple[str, str], list[str]],
    updated: list[tuple[str, str]],
    update_kind: dict[tuple[str, str], Literal["relative", "absolute"]],
    hard: bool,
) -> list[Question]:
    questions: list[Question] = []

    def pick(base: str, variants: tuple[str, ...]) -> str:
        """The v1 wording, or in hard data one of the paraphrases (or the v1 wording) at random."""
        return rng.choice((base, *variants)) if hard else base

    def add(
        qtype: QuestionType,
        text: str,
        answer: str,
        gold: list[str],
        subtype: Literal["relative", "absolute"] | None = None,
    ) -> None:
        questions.append(
            Question(
                id=f"{history_id}-q{len(questions):02d}",
                type=qtype,
                question=text,
                answer=answer,
                gold=gold,
                subtype=subtype,
            )
        )

    def simple(company: str, name: str, qtype: QuestionType) -> None:
        attr = ATTRIBUTES[name]
        text = pick(attr.question, attr.question_variants).format(co=company)
        subtype = update_kind.get((company, name)) if qtype == "updated" else None
        add(qtype, text, current[company, name][0], list(gold_ids[company, name]), subtype)

    untouched = [(c, a) for c in companies for a in ATTRIBUTES if (c, a) not in updated]
    for company, name in rng.sample(untouched, 3):
        simple(company, name, "single")
    for company, name in rng.sample(updated, min(2, len(updated))):
        simple(company, name, "updated")

    recruiter_of = dict(zip(companies, people, strict=True))
    for company in rng.sample(companies, 2):
        name = rng.choice(["deadline", "interview", "location", "salary"])
        value = current[company, name][0]
        recruiter_utt = current[company, "recruiter"][1]
        template = pick(MULTIHOP_TEMPLATE, MULTIHOP_VARIANTS)
        text = template.format(phrase=ATTRIBUTES[name].phrase, person=recruiter_of[company])
        add("multihop", text, value, [recruiter_utt, *gold_ids[company, name]])

    for a, b in (rng.sample(companies, 2) for _ in range(2)):
        order = sorted((a, b), key=lambda c: _day_of_year(current[c, "interview"][0]))
        gold = [*gold_ids[a, "interview"], *gold_ids[b, "interview"]]
        add("temporal", pick(TEMPORAL_TEMPLATE, TEMPORAL_VARIANTS).format(a=a, b=b), order[0], gold)
    return questions


def _day_of_year(text: str) -> tuple[int, int]:
    month, day = text.split()
    return MONTHS.index(month), int(day)


def session_datetime(day: str, index: int) -> datetime:
    """Timestamp for the ``index``-th utterance of a session dated ``day`` (keeps order stable)."""
    return datetime.fromisoformat(day).replace(hour=12, tzinfo=UTC) + timedelta(minutes=index)
