"""Benchmark: generator, fake model, runner, report and CLI, all offline."""

from __future__ import annotations

import json

import httpx
import pytest

from jobhunt_bench import cli
from jobhunt_bench.fake_llm import UNKNOWN, FakeModel
from jobhunt_bench.generator import ATTRIBUTES, QUESTION_TYPES, Dataset, generate
from jobhunt_bench.llm import OpenAICompatModel
from jobhunt_bench.report import bootstrap_ci, render_report
from jobhunt_bench.runner import CONDITIONS, QuestionResult, is_correct, run_condition
from jobhunt_mcp.embedders import FakeEmbedder


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return generate(n=12, seed=7)


@pytest.fixture(scope="module")
def results(dataset) -> dict[str, list[QuestionResult]]:
    return {
        name: run_condition(dataset, condition, FakeModel(), FakeEmbedder())
        for name, condition in CONDITIONS.items()
    }


def accuracy(rows: list[QuestionResult], qtype: str | None = None) -> float:
    rows = [r for r in rows if qtype in (None, r.type)]
    return sum(r.correct for r in rows) / len(rows)


# -- generator ---------------------------------------------------------------------


def test_generation_is_reproducible_and_seed_dependent():
    assert generate(5, seed=1) == generate(5, seed=1)
    assert generate(5, seed=1) != generate(5, seed=2)
    assert generate(3, seed=1).histories == generate(5, seed=1).histories[:3]


def test_generation_rejects_bad_sizes():
    with pytest.raises(ValueError):
        generate(0, seed=1)
    with pytest.raises(ValueError):
        generate(1, seed=1, companies_per_history=1)


def test_every_question_type_is_present_with_valid_gold(dataset):
    for history in dataset.histories:
        utterances = {u.id: u for s in history.sessions for u in s.utterances}
        assert {q.type for q in history.questions} >= {"single", "multihop", "temporal"}
        for q in history.questions:
            assert q.gold and all(g in utterances for g in q.gold)
            assert len({u.id for u in utterances.values()}) == len(utterances)
    assert {q.type for h in dataset.histories for q in h.questions} == set(QUESTION_TYPES)


def test_gold_utterances_actually_contain_the_answer(dataset):
    for history in dataset.histories:
        utterances = {u.id: u.text for s in history.sessions for u in s.utterances}
        for q in history.questions:
            if q.type == "temporal":
                continue  # the answer is a company name found in both gold statements
            assert q.answer in utterances[q.gold[-1]], q


def test_updated_questions_point_at_a_later_update(dataset):
    order = {}
    for history in dataset.histories:
        for s_index, session in enumerate(history.sessions):
            for u in session.utterances:
                order[u.id] = (s_index, u.kind)
        for q in history.questions:
            if q.type == "updated":
                assert order[q.gold[0]][1] == "update"
                assert order[q.gold[0]][0] >= 1


def test_each_history_has_distractors_and_multiple_sessions(dataset):
    for history in dataset.histories:
        kinds = {u.kind for s in history.sessions for u in s.utterances}
        assert {"fact", "mention", "chatter"} <= kinds
        assert len(history.sessions) >= 2


# -- scoring and the fake model ----------------------------------------------------


def test_is_correct_is_case_and_punctuation_insensitive_but_exact_on_tokens():
    assert is_correct("It is on Nov 21.", "Nov 21")
    assert is_correct("PRIYA NAIR", "Priya Nair")
    assert is_correct("About $130K a year", "$130k")
    assert not is_correct("Nov 215", "Nov 21")
    assert not is_correct("Nov 2", "Nov 21")
    assert not is_correct(UNKNOWN, "Nov 21")


def test_is_correct_accepts_the_ways_real_models_write_dates_and_pay():
    for said in ("November 21", "November 21st.", "21 November", "the 21st of Nov", "Nov. 21",
                 "2026-11-21", "**Nov 21**"):  # fmt: skip
        assert is_correct(said, "Nov 21"), said
    for said in ("$130,000", "$130K per year", "130k", "130,000 USD", "$130 thousand"):
        assert is_correct(said, "$130k"), said
    assert not is_correct("November 2", "Nov 21")
    assert not is_correct("$1,300,000", "$130k")
    assert not is_correct("$13,000", "$130k")


def test_fake_model_answers_from_memory_and_never_guesses():
    model = FakeModel()
    memories = [
        "Acme's application deadline is Nov 3.",
        "Update: the Acme application deadline moved to Nov 9.",
    ]
    question = ATTRIBUTES["deadline"].question.format(co="Acme")
    assert model.answer(question, lambda q: memories) == "Nov 3"  # trusts the top-ranked memory
    assert model.answer(question, lambda q: memories[1:]) == "Nov 9"
    assert model.answer(question, lambda q: []) == UNKNOWN
    assert model.answer("What colour is the sky?", lambda q: memories) == UNKNOWN


def test_fake_model_does_two_hops_for_multihop_questions():
    store = {
        "recruiter Priya Nair": ["My recruiter at Acme is Priya Nair."],
        "Acme salary": ["The Acme role pays $120k."],
    }
    question = "What is the salary at the company where Priya Nair is my recruiter?"
    assert FakeModel().answer(question, lambda q: store.get(q, [])) == "$120k"
    assert FakeModel().answer(question, lambda q: []) == UNKNOWN


def test_fake_model_compares_dates_for_temporal_questions():
    facts = {
        "Acme interview date": ["My Acme interview is on Dec 3."],
        "Globex interview date": ["My Globex interview is on Nov 20."],
    }
    q = "Which interview is earlier, Acme or Globex?"
    assert FakeModel().answer(q, lambda query: facts[query]) == "Globex"


# -- runner ------------------------------------------------------------------------


def test_no_memory_baseline_scores_zero_and_has_no_recall(results):
    rows = results["none"]
    assert all(not r.correct for r in rows)
    assert all(r.recall_at_1 is None and r.recall_at_5 is None for r in rows)


def test_every_condition_covers_every_question(dataset, results):
    expected = sum(len(h.questions) for h in dataset.histories)
    assert {len(rows) for rows in results.values()} == {expected}


def test_keyword_retrieval_answers_nearly_everything(results):
    assert accuracy(results["keyword"]) >= 0.95
    assert accuracy(results["hybrid"]) >= 0.9


def test_recall_metrics_are_fractions_and_k5_dominates_k1(results):
    for name, rows in results.items():
        if name == "none":
            continue
        for r in rows:
            assert 0.0 <= r.recall_at_1 <= r.recall_at_5 <= 1.0


def test_multihop_recall_counts_the_share_of_gold_memories(results):
    # One search with the question text cannot also find the second hop's memory.
    multihop = [r for r in results["keyword"] if r.type == "multihop"]
    assert {r.recall_at_5 for r in multihop} <= {0.5, 1.0}
    assert accuracy(results["keyword"], "multihop") > 0.9  # but two tool calls can


def test_superseding_is_what_makes_updated_facts_answerable(results):
    assert accuracy(results["hybrid"], "updated") > 0.9
    assert accuracy(results["hybrid-no-supersede"], "updated") < 0.5


def test_recency_condition_runs_with_its_own_time_constant(dataset):
    import dataclasses

    sharp = dataclasses.replace(CONDITIONS["hybrid-recency"], recency_days=1.0)
    rows = run_condition(dataset, sharp, FakeModel(), FakeEmbedder())
    assert accuracy(rows) < accuracy(
        run_condition(dataset, CONDITIONS["hybrid"], FakeModel(), FakeEmbedder())
    )


# -- report ------------------------------------------------------------------------


def test_bootstrap_ci_properties():
    est = bootstrap_ci([1.0] * 10)
    assert (est.mean, est.low, est.high, est.n) == (1.0, 1.0, 1.0, 10)
    values = [1.0] * 30 + [0.0] * 70
    est = bootstrap_ci(values)
    assert est.mean == pytest.approx(0.3)
    assert est.low < 0.3 < est.high
    assert est.low > 0.2
    assert est.high < 0.4
    assert bootstrap_ci(values) == est  # seeded, so reproducible
    assert str(est) == f"{est.mean:.2f} [{est.low:.2f}, {est.high:.2f}]"
    wider = bootstrap_ci(values[::10])
    assert wider.high - wider.low > est.high - est.low  # fewer samples, wider interval
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_report_has_a_table_per_question_type_and_marks_the_baseline(results):
    rows = [r for rs in results.values() for r in rs]
    text = render_report(rows)
    assert "### All questions" in text
    for qtype in QUESTION_TYPES:
        assert f"### Question type: {qtype}" in text
    assert "| none |" in text and "n/a" in text
    for name in CONDITIONS:
        assert f"| {name} |" in text
    assert "recall@1" in text and "recall@5" in text and "answer accuracy" in text
    assert "[" in text  # confidence intervals
    with pytest.raises(ValueError):
        render_report([])


# -- CLI end to end ----------------------------------------------------------------


def test_cli_generate_run_report(tmp_path, capsys):
    data, out, md = tmp_path / "data.json", tmp_path / "results.json", tmp_path / "report.md"
    assert cli.main(["generate", "--n", "6", "--seed", "3", "--out", str(data)]) == 0
    assert len(json.loads(data.read_text())["histories"]) == 6

    assert cli.main(["run", "--data", str(data), "--out", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert {r["condition"] for r in rows} == set(CONDITIONS)

    # Re-running one condition replaces its rows and leaves the others alone.
    assert cli.main(["run", "--mode", "keyword", "--data", str(data), "--out", str(out)]) == 0
    assert len(json.loads(out.read_text())) == len(rows)

    capsys.readouterr()
    assert cli.main(["report", "--results", str(out), "--out", str(md)]) == 0
    printed = capsys.readouterr().out
    assert "### All questions" in printed
    assert md.read_text().strip() == printed.strip()


def test_cli_runs_a_single_mode_into_a_fresh_file(tmp_path):
    data, out = tmp_path / "d.json", tmp_path / "r.json"
    cli.main(["generate", "--n", "2", "--seed", "1", "--out", str(data)])
    cli.main(["run", "--mode", "none", "--data", str(data), "--out", str(out)])
    assert {r["condition"] for r in json.loads(out.read_text())} == {"none"}


# -- real-model client (against a mocked endpoint) ---------------------------------


def _chat_response(message: dict) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": message}]})


def test_openai_compat_model_runs_the_recall_tool_loop():
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        assert request.url == "http://llm.test/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer secret"
        if len(requests) == 1:
            return _chat_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "recall_memory",
                                "arguments": json.dumps({"query": "Acme deadline"}),
                            },
                        }
                    ],
                }
            )
        return _chat_response({"role": "assistant", "content": " Jan 20 "})

    model = OpenAICompatModel(
        "test-model",
        "http://llm.test/v1/",
        "secret",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    asked = []
    answer = model.answer(
        "When is the Acme deadline?", lambda q: asked.append(q) or ["Acme deadline is Jan 20"]
    )
    assert answer == "Jan 20"
    assert asked == ["Acme deadline"]
    assert requests[0]["tools"][0]["function"]["name"] == "recall_memory"
    tool_message = requests[1]["messages"][-1]
    assert tool_message["role"] == "tool" and "Jan 20" in tool_message["content"]


def test_openai_compat_model_needs_a_model_name(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="LLM_MODEL"):
        OpenAICompatModel()


def test_cluster_bootstrap_is_wider_when_groups_are_correlated():
    # 20 histories, each with 5 identical outcomes: really 20 observations, not 100.
    values = [float(h % 2) for h in range(20) for _ in range(5)]
    groups = [str(h) for h in range(20) for _ in range(5)]
    naive = bootstrap_ci(values)
    clustered = bootstrap_ci(values, groups=groups)
    assert clustered.mean == naive.mean
    assert clustered.high - clustered.low > naive.high - naive.low
    with pytest.raises(ValueError, match="one label per value"):
        bootstrap_ci(values, groups=groups[:-1])


def test_rescore_regrades_saved_predictions_without_a_model(tmp_path, capsys):
    data, results = tmp_path / "d.json", tmp_path / "r.json"
    assert cli.main(["generate", "--n", "2", "--seed", "3", "--out", str(data)]) == 0
    assert cli.main(["run", "--mode", "keyword", "--data", str(data), "--out", str(results)]) == 0
    saved = results.read_text()
    # Pretend a real model wrote dates its own way and the old checker marked them wrong.
    dataset = Dataset.model_validate_json(data.read_text())
    answers = {q.id: q.answer for h in dataset.histories for q in h.questions}
    rows = json.loads(saved)
    for row in rows:
        row["prediction"] = answers[row["question_id"]].replace("Nov", "November")
        row["correct"] = False
    results.write_text(json.dumps(rows))
    assert cli.main(["rescore", "--data", str(data), "--results", str(results)]) == 0
    assert all(row["correct"] for row in json.loads(results.read_text()))
    assert "changed" in capsys.readouterr().out


def test_results_record_the_searches_the_model_made():
    dataset = generate(2, seed=5)
    results = run_condition(dataset, CONDITIONS["keyword"], FakeModel(), None)
    assert all(r.searches for r in results)
    multihop = next(r for r in results if r.type == "multihop")
    assert len(multihop.searches) == 2  # find the company, then ask about it
    assert all(s.found for s in multihop.searches)
    none = run_condition(dataset, CONDITIONS["none"], FakeModel(), None)
    assert all(s.found == [] for r in none for s in r.searches)


def test_ask_prints_one_answer(tmp_path, capsys):
    data = tmp_path / "d.json"
    cli.main(["generate", "--n", "1", "--seed", "2", "--out", str(data)])
    assert cli.main(["ask", "--data", str(data), "--model", "fake", "--question", "1"]) == 0
    out = capsys.readouterr().out
    assert "gold:" in out and "(right)" in out and "searched" in out


def test_tool_reply_names_the_query_and_handles_empty_results():
    call = {"id": "c1", "function": {"name": "recall_memory", "arguments": '{"query": "Acme pay"}'}}
    reply = OpenAICompatModel._run_tool(call, lambda q: ["The Acme role pays $120k."])
    assert reply["role"] == "tool" and reply["name"] == "recall_memory"
    assert "'Acme pay'" in reply["content"] and "1. The Acme role pays $120k." in reply["content"]
    # Ollama may send arguments as an object rather than a JSON string
    call["function"]["arguments"] = {"query": "Globex"}
    assert (
        "No remembered statements match 'Globex'"
        in OpenAICompatModel._run_tool(call, lambda q: [])["content"]
    )
