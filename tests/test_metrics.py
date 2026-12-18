from __future__ import annotations

import json

import httpx

from jobhunt_bench import cli
from jobhunt_bench.fake_llm import FakeModel
from jobhunt_bench.generator import generate
from jobhunt_bench.llm import OpenAICompatModel, Usage
from jobhunt_bench.runner import CONDITIONS, QuestionResult, run_condition
from jobhunt_mcp.embedders import FakeEmbedder


def _model(handler) -> OpenAICompatModel:
    return OpenAICompatModel("m1", "http://x/v1", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_usage_sums_and_tolerates_missing():
    u = Usage()
    u.add({"prompt_tokens": 10, "completion_tokens": 2})
    u.add(None)
    u.add({"prompt_tokens": 5})
    assert (u.calls, u.prompt_tokens, u.completion_tokens) == (3, 15, 2)
    empty = Usage()
    empty.add({})
    assert (empty.calls, empty.prompt_tokens, empty.completion_tokens) == (1, None, None)


def test_openai_model_sums_usage_across_tool_loop():
    replies = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "1",
                                    "function": {"name": "recall_memory", "arguments": '{"query": "q"}'},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 7},
            },
            {"choices": [{"message": {"role": "assistant", "content": "Dec 9"}}]},  # no usage
        ]
    )
    model = _model(lambda request: httpx.Response(200, json=next(replies)))
    assert model.answer("when?", lambda q: ["x"]) == "Dec 9"
    assert (model.last_usage.calls, model.last_usage.prompt_tokens, model.last_usage.completion_tokens) == (
        2,
        100,
        7,
    )
    assert model.name == "m1"


def test_results_record_model_latency_and_tokens():
    class Scripted:
        name = "tiny"
        last_usage = Usage(calls=2, prompt_tokens=30, completion_tokens=4)

        def answer(self, question, recall):
            return "I don't know"

    dataset = generate(1, seed=2)
    result = run_condition(dataset, CONDITIONS["keyword"], Scripted(), FakeEmbedder())[0]
    assert result.model == "tiny"
    assert result.latency_ms is not None and result.latency_ms >= 0
    assert (result.prompt_tokens, result.completion_tokens, result.model_calls) == (30, 4, 2)

    fake = run_condition(dataset, CONDITIONS["keyword"], FakeModel(), FakeEmbedder())[0]
    assert fake.model == "fake" and fake.prompt_tokens is None and fake.latency_ms is not None


def test_old_results_without_new_fields_still_load():
    old = {
        "condition": "keyword", "history_id": "h", "question_id": "q", "type": "single",
        "recall_at_1": 1.0, "recall_at_5": 1.0, "correct": True, "prediction": "x",
    }  # fmt: skip
    r = QuestionResult.model_validate(old)
    assert r.model == "fake" and r.latency_ms is None and r.model_calls is None


def test_run_replaces_only_the_same_condition_and_model(tmp_path, monkeypatch):
    data, out = tmp_path / "d.json", tmp_path / "r.json"
    cli.main(["generate", "--n", "2", "--out", str(data)])
    assert cli.main(["run", "--mode", "keyword", "--data", str(data), "--out", str(out)]) == 0
    rows = json.loads(out.read_text())
    other = [{**r, "model": "other"} for r in rows]
    out.write_text(json.dumps([*rows, *other]))
    cli.main(["run", "--mode", "keyword", "--data", str(data), "--out", str(out)])
    after = json.loads(out.read_text())
    assert len(after) == len(rows) * 2
    assert sorted({r["model"] for r in after}) == ["fake", "other"]


def test_run_hybrid_extract_with_fake_extractor(tmp_path):
    data, out = tmp_path / "d.json", tmp_path / "r.json"
    cli.main(["generate", "--n", "2", "--out", str(data)])
    assert cli.main(["run", "--mode", "hybrid-extract", "--data", str(data), "--out", str(out)]) == 0
    assert {r["condition"] for r in json.loads(out.read_text())} == {"hybrid-extract"}


def test_report_splits_by_model_and_shows_cost():
    from jobhunt_bench.fake_llm import FakeModel
    from jobhunt_bench.generator import generate
    from jobhunt_bench.report import render_report
    from jobhunt_bench.runner import CONDITIONS, run_condition

    rows = run_condition(generate(2, seed=4), CONDITIONS["keyword"], FakeModel(), None)
    other = [
        r.model_copy(update={"model": "bigger", "latency_ms": 120.0, "prompt_tokens": 300}) for r in rows
    ]
    text = render_report(rows + other)
    assert "## Model: bigger" in text and "## Model: fake" in text
    assert "| bigger | keyword |" in text and "| 120 | 300 |" in text


def test_model_retries_timeouts_then_succeeds():
    import httpx

    from jobhunt_bench.llm import OpenAICompatModel

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=request)
        if calls["n"] == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Dec 9"}}]})

    model = OpenAICompatModel(
        "m",
        "http://llm.test/v1",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_waits=(0, 0),
    )
    assert model.answer("When?", lambda q: []) == "Dec 9"
    assert calls["n"] == 3


def test_model_gives_a_clear_error_after_the_last_retry():
    import httpx
    import pytest

    from jobhunt_bench.llm import OpenAICompatModel

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    model = OpenAICompatModel(
        "m",
        "http://llm.test/v1",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_waits=(0,),
    )
    with pytest.raises(RuntimeError, match=r"failed 2 times.*ollama ps"):
        model.answer("When?", lambda q: [])


def test_run_saves_after_each_history_and_resumes(tmp_path, monkeypatch):
    import contextlib
    import json

    from jobhunt_bench import cli, runner

    data, out = tmp_path / "d.json", tmp_path / "r.json"
    cli.main(["generate", "--n", "3", "--seed", "2", "--out", str(data)])
    original = runner._run_history
    seen: list[str] = []

    def crash_on_third(history, *args, **kwargs):
        if len(seen) == 2:
            raise KeyboardInterrupt  # the terminal died mid-run
        seen.append(history.id)
        return original(history, *args, **kwargs)

    monkeypatch.setattr(runner, "_run_history", crash_on_third)
    with contextlib.suppress(KeyboardInterrupt):
        cli.main(["run", "--mode", "keyword", "--data", str(data), "--out", str(out)])
    saved = {r["history_id"] for r in json.loads(out.read_text())}
    assert saved == set(seen)  # two histories survived the crash

    monkeypatch.setattr(runner, "_run_history", original)
    cli.main(["run", "--mode", "keyword", "--data", str(data), "--out", str(out), "--resume"])
    rows = json.loads(out.read_text())
    assert len({r["history_id"] for r in rows}) == 3
    assert len(rows) == len({(r["history_id"], r["question_id"]) for r in rows})  # no duplicates


def test_model_caps_reply_length():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Dec 9"}}]})

    _model(handler).answer("When?", lambda q: [])
    assert seen[0]["max_tokens"] == 512


class _FlakyModel:
    """Fails on chosen calls the way OpenAICompatModel does after its last retry."""

    name = "flaky"

    def __init__(self, fail_every: bool = False) -> None:
        self.fake, self.fail_every, self.calls = FakeModel(), fail_every, 0

    def answer(self, question, recall):
        self.calls += 1
        if self.fail_every or self.calls == 2:
            raise RuntimeError("failed 4 times (last: ReadTimeout)")
        return self.fake.answer(question, recall)


def test_one_stuck_question_is_scored_wrong_and_the_run_goes_on():
    rows = run_condition(generate(2, seed=3), CONDITIONS["keyword"], _FlakyModel(), None)
    errors = [r for r in rows if r.prediction.startswith("[model error]")]
    assert len(errors) == 1 and not errors[0].correct
    assert len({r.history_id for r in rows}) == 2


def test_run_stops_when_every_call_fails():
    import pytest

    with pytest.raises(RuntimeError, match="in a row"):
        run_condition(generate(3, seed=3), CONDITIONS["keyword"], _FlakyModel(fail_every=True), None)
