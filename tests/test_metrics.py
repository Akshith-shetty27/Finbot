import pytest

from finbot.evalset import EvalQuery, Judgement, load_queries, save_queries
from finbot.metrics import hit_at_k, percentile, precision_at_k, reciprocal_rank


def test_precision_at_k_uses_k_as_denominator():
    rel = {"a", "c"}
    assert precision_at_k(["a", "b", "c", "d", "e"], rel, 5) == pytest.approx(0.4)
    assert precision_at_k(["a", "c"], rel, 5) == pytest.approx(0.4)  # missing slots count as misses
    assert precision_at_k(["a", "b"], rel, 1) == 1.0


def test_hit_and_mrr():
    assert hit_at_k(["x", "y", "a"], {"a"}, 2) == 0.0
    assert hit_at_k(["x", "y", "a"], {"a"}, 3) == 1.0
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x"], {"a"}) == 0.0


def test_percentile_matches_numpy_linear():
    vals = [10, 20, 30, 40, 100]
    assert percentile(vals, 50) == 30
    assert percentile(vals, 95) == pytest.approx(88.0)


def test_eval_query_round_trip(tmp_path):
    q = EvalQuery("q001", "What?", "2023-01-01", "2023-02-01", "art", "Title",
                  [Judgement("p1", True, "answers it"), Judgement("p2", False, "off topic")])
    save_queries([q], tmp_path / "q.jsonl")
    (loaded,) = load_queries(tmp_path / "q.jsonl")
    assert loaded.relevant == {"p1"} and loaded.judged == {"p1", "p2"}
    assert loaded.date_filtered and loaded.start_date.year == 2023
