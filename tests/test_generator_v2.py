"""v2 generator: dev/test split, hard difficulty, long histories."""

from __future__ import annotations

import hashlib
import json
import re

from jobhunt_bench import cli
from jobhunt_bench.fake_llm import UNKNOWN, FakeModel
from jobhunt_bench.generator import (
    ATTRIBUTES,
    MONTHS,
    Dataset,
    _parse_day,
    generate,
)

# Hashes of generate(10, 1) and generate(3, 7) taken before the v2 changes: v1 results stay reproducible.
V1_HASHES = {
    (10, 1): "4ab823400a16b93e45528bd0aa761036a54926d41eee4977f7e112f92a4b7128",
    (3, 7): "7670ddf956c5a6d412facda427a4b65960e7067adf35ba2983b6f1d2a0ac9390",
}


def _canon(ds: Dataset) -> str:
    out = []
    for h in ds.histories:
        d = h.model_dump()
        for q in d["questions"]:
            q.pop("subtype", None)
        out.append(d)
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


def _texts(ds: Dataset) -> set[str]:
    return {u.text for h in ds.histories for s in h.sessions for u in s.utterances}


def test_default_generation_matches_v1_exactly():
    for (n, seed), digest in V1_HASHES.items():
        ds = generate(n, seed)
        assert _canon(ds) == digest
        assert (ds.split, ds.difficulty, ds.long) == ("dev", "easy", False)
        assert all(q.subtype is None for h in ds.histories for q in h.questions)


def test_old_dataset_files_still_load():
    data = json.loads(generate(2, 1).model_dump_json())
    for key in ("split", "difficulty", "long"):
        del data[key]
    for h in data["histories"]:
        for q in h["questions"]:
            del q["subtype"]
    ds = Dataset.model_validate(data)
    assert (ds.split, ds.difficulty) == ("dev", "easy")


def test_test_split_is_disjoint_and_reproducible():
    dev, test = generate(8, 1), generate(8, 1, split="test")
    assert test.split == "test" and test == generate(8, 1, split="test")
    assert dev.histories != test.histories
    dev_questions = {q.question for h in dev.histories for q in h.questions}
    assert _texts(dev) != _texts(test)
    # same history layout is never copied across splits
    assert not any(a.sessions == b.sessions for a in dev.histories for b in test.histories)
    assert dev_questions != {q.question for h in test.histories for q in h.questions}


def test_hard_is_deterministic_and_changes_data():
    hard = generate(6, 3, difficulty="hard")
    assert hard == generate(6, 3, difficulty="hard") and hard.difficulty == "hard"
    assert hard != generate(6, 3)


def _updates(ds):
    return {u.id: u for h in ds.histories for s in h.sessions for u in s.utterances if u.kind == "update"}


def test_hard_updates_have_no_v1_cue_words_and_relative_gold_is_computed():
    ds = generate(30, 5, difficulty="hard")
    updates = _updates(ds)
    assert updates
    for u in updates.values():
        assert not re.search(r"Update:|moved to|rescheduled to", u.text)
    rel = [q for h in ds.histories for q in h.questions if q.subtype == "relative"]
    assert rel and {q.subtype for h in ds.histories for q in h.questions if q.type == "updated"} == {
        "relative",
        "absolute",
    }
    pattern = re.compile(ATTRIBUTES["deadline"].value_re)
    for h in ds.histories:
        by_id = {u.id: u for s in h.sessions for u in s.utterances}
        for q in h.questions:
            if q.subtype != "relative":
                continue
            old = by_id[q.gold[0]].text
            assert len(q.gold) == 2 and by_id[q.gold[1]].kind == "update"
            old_day = _parse_day(pattern.search(old).group(1))
            new_day = _parse_day(q.answer)
            delta = (new_day - old_day).days
            text = by_id[q.gold[1]].text
            assert delta != 0 and abs(delta) <= 14
            later = re.search(r"back|later|more days|pushed out", text)
            earlier = re.search(r"up |earlier|sooner", text)
            assert bool(later) != bool(earlier)
            assert (delta > 0) == bool(later)
            assert q.answer.split()[0] in MONTHS


def test_hard_questions_are_paraphrased():
    v1 = [re.compile(re.escape(a.question).replace(r"\{co\}", "[A-Za-z]+")) for a in ATTRIBUTES.values()]
    v1.append(re.compile("Which interview is earlier, .*|What is the .* at the company where .*"))
    hard = [q.question for h in generate(30, 9, difficulty="hard").histories for q in h.questions]
    easy = [q.question for h in generate(30, 9).histories for q in h.questions]
    assert all(any(p.fullmatch(q) for p in v1) for q in easy)
    assert sum(not any(p.fullmatch(q) for p in v1) for q in hard) > len(hard) // 2


def test_fake_model_handles_paraphrases_but_not_relative_updates():
    ds = generate(20, 2, difficulty="hard")
    model = FakeModel()
    ok_single = bad_rel = n_rel = 0
    for h in ds.histories:
        texts = [u.text for s in h.sessions for u in s.utterances]

        def recall(query, texts=texts):
            return texts  # perfect retrieval, newest last: fake reads the first match

        for q in h.questions:
            got = model.answer(q.question, recall)
            if q.type == "single":
                ok_single += got == q.answer
            if q.subtype == "relative":
                n_rel += 1
                bad_rel += got != q.answer
            assert got != UNKNOWN or q.type != "single"
    assert ok_single > 0 and n_rel > 0 and bad_rel == n_rel


def test_long_histories_have_500_statements_and_valid_gold():
    ds = generate(2, 4, long=True)
    assert ds.long
    for h in ds.histories:
        utts = {u.id: u for s in h.sessions for u in s.utterances}
        assert len(utts) >= 500 and len(h.sessions) == 12
        for q in h.questions:
            assert q.gold and all(g in utts for g in q.gold)
    assert generate(2, 4, long=True) == ds
    hard = generate(2, 4, long=True, difficulty="hard")
    assert all(len(u) >= 500 for u in [[u for s in h.sessions for u in s.utterances] for h in hard.histories])


def test_size_parameters():
    ds = generate(
        1, 1, companies_per_history=8, sessions_per_history=4, mentions_per_company=1, chatter_per_session=3
    )
    stats = [u.kind for s in ds.histories[0].sessions for u in s.utterances]
    assert stats.count("chatter") == 12 and stats.count("mention") == 8


def test_cli_generate_flags(tmp_path):
    out = tmp_path / "d.json"
    assert (
        cli.main(
            [
                "generate",
                "--n",
                "2",
                "--seed",
                "1",
                "--split",
                "test",
                "--difficulty",
                "hard",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    ds = Dataset.model_validate_json(out.read_text())
    assert (ds.split, ds.difficulty, ds.long) == ("test", "hard", False)
