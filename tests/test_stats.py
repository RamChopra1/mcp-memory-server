"""Paired statistics and `report --compare`, with hand-checkable cases."""

from __future__ import annotations

import pytest

from jobhunt_bench import cli
from jobhunt_bench.report import render_compare
from jobhunt_bench.runner import QuestionResult
from jobhunt_bench.stats import mcnemar_exact, paired_bootstrap


def test_identical_inputs_give_zero_difference_and_p_one():
    x = [1, 0, 1, 1, 0, 1]
    groups = ["a", "a", "b", "b", "c", "c"]
    diff = paired_bootstrap(x, x, groups)
    assert (diff.mean, diff.low, diff.high, diff.n) == (0.0, 0.0, 0.0, 6)
    test = mcnemar_exact(x, x)
    assert (test.p_value, test.a_only, test.b_only) == (1.0, 0, 0)


def test_ten_discordant_pairs_one_way():
    test = mcnemar_exact([1] * 10, [0] * 10)
    assert test.a_only == 10 and test.b_only == 0
    assert test.p_value == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact([0] * 10, [1] * 10).p_value == pytest.approx(2 * 0.5**10)


def test_mcnemar_balanced_and_mixed():
    assert mcnemar_exact([1, 0], [0, 1]).p_value == 1.0  # 1 vs 1: capped at 1
    # 2 vs 6: 2 * (1 + 8 + 28) / 256
    a = [1, 1] + [0] * 6 + [1, 0]
    b = [0, 0] + [1] * 6 + [1, 0]
    test = mcnemar_exact(a, b)
    assert (test.a_only, test.b_only) == (2, 6)
    assert test.p_value == pytest.approx(2 * 37 / 256)


def test_paired_bootstrap_constant_gain_has_tight_interval():
    a = [1, 1, 1, 0] * 5
    b = [0, 1, 0, 0] * 5
    groups = [f"h{i // 4}" for i in range(20)]
    diff = paired_bootstrap(a, b, groups, n_resamples=500)
    assert diff.mean == pytest.approx(0.5)
    assert diff.low == pytest.approx(0.5) and diff.high == pytest.approx(0.5)  # every history is alike
    assert paired_bootstrap(a, b, groups, n_resamples=500) == diff  # seeded


def test_paired_bootstrap_interval_covers_mean_and_validates():
    a = [1, 1, 0, 1, 1, 0, 1, 1]
    b = [0, 1, 0, 0, 1, 0, 1, 0]
    diff = paired_bootstrap(a, b, list("aabbccdd"))
    assert diff.low <= diff.mean <= diff.high and diff.low > -1 and diff.high < 1
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 0], ["a"])
    with pytest.raises(ValueError):
        paired_bootstrap([], [], [])


def _row(condition, history, qid, qtype, correct, **extra):
    return QuestionResult(
        condition=condition,
        history_id=history,
        question_id=qid,
        type=qtype,
        recall_at_1=1.0,
        recall_at_5=1.0,
        correct=correct,
        prediction="x",
        **extra,
    )


def _results():
    rows = []
    for h in range(6):
        for q, qtype in enumerate(["single", "temporal"]):
            rows.append(_row("hybrid", f"h{h}", f"h{h}-q{q}", qtype, True))
            rows.append(_row("keyword", f"h{h}", f"h{h}-q{q}", qtype, qtype == "single" and h % 2 == 0))
    return rows


def test_render_compare_table():
    text = render_compare(_results(), "hybrid", "keyword")
    lines = [ln for ln in text.splitlines() if ln.startswith("| ")]
    assert "McNemar p" in lines[0]
    all_row = next(ln for ln in lines if ln.startswith("| all "))
    # 12 questions; keyword right on 3 of them; hybrid-only discordant = 9
    assert "| 12 | 1.00 | 0.25 | +0.75" in all_row and all_row.endswith("| 9 | 0 |")
    assert any(ln.startswith("| temporal ") for ln in lines)


def test_render_compare_errors():
    with pytest.raises(ValueError, match="'nope' not found"):
        render_compare(_results(), "hybrid", "nope")


def test_compare_with_models_requires_a_choice():
    rows = [r.model_copy() for r in _results()]

    # Results from today's runner carry no model, so exercise the filter with a stand-in row type.
    class WithModel:
        def __init__(self, row, model):
            self._row, self.model = row, model

        def __getattr__(self, name):
            return getattr(self._row, name)

    mixed = [WithModel(r, "m1") for r in rows] + [WithModel(r, "m2") for r in rows]
    with pytest.raises(ValueError, match="--model"):
        render_compare(mixed, "hybrid", "keyword")
    assert "(m1)" in render_compare(mixed, "hybrid", "keyword", model="m1")
    with pytest.raises(ValueError, match="no results for model"):
        render_compare(mixed, "hybrid", "keyword", model="zzz")


def test_cli_compare(tmp_path, capsys):
    path = tmp_path / "r.json"
    path.write_bytes(cli._RESULTS.dump_json(_results()))
    assert cli.main(["report", "--results", str(path), "--compare", "hybrid", "keyword"]) == 0
    assert "hybrid vs keyword" in capsys.readouterr().out
    assert cli.main(["report", "--results", str(path), "--compare", "hybrid", "nope"]) == 2
    assert "not found" in capsys.readouterr().err
