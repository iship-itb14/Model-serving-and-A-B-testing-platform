import itertools
import random
from collections import Counter

import pytest

from modelgate.router.selection import NoRoutableVersion, choose_version, parse_weights, pick


def test_parse_weights_sorts_and_drops_zero():
    assert parse_weights({"v2": "10", "v1": "90", "v3": "0"}) == [("v1", 90), ("v2", 10)]


@pytest.mark.parametrize("raw", [{}, {"v1": "0"}, {"v1": 0, "v2": 0}])
def test_no_positive_weight_raises(raw):
    with pytest.raises(NoRoutableVersion):
        parse_weights(raw)


@pytest.mark.parametrize("raw", [{"v1": "abc"}, {"v1": "-5", "v2": "105"}, {"v1": None}])
def test_malformed_weights_raise(raw):
    with pytest.raises(NoRoutableVersion):
        parse_weights(raw)


def test_pick_boundaries():
    w = [("v1", 90), ("v2", 10)]
    assert pick(w, 0.0) == "v1"
    assert pick(w, 0.8999999) == "v1"
    assert pick(w, 0.9) == "v2"
    assert pick(w, 0.9999999) == "v2"
    with pytest.raises(ValueError):
        pick(w, 1.0)


def test_zero_weight_version_never_chosen():
    rng = random.Random(0)
    raw = {"v1": "50", "v2": "0", "v3": "50"}
    chosen = {choose_version(raw, rng=rng) for _ in range(20_000)}
    assert chosen == {"v1", "v3"}


def test_single_version_at_100_always_chosen():
    rng = random.Random(1)
    assert {choose_version({"v1": "100", "v2": "0"}, rng=rng) for _ in range(1000)} == {"v1"}


@pytest.mark.parametrize("weights", [{"v1": 90, "v2": 10}, {"v1": 50, "v2": 50}, {"a": 70, "b": 20, "c": 10}])
def test_split_proportions_converge(weights):
    rng = random.Random(42)
    n = 100_000
    counts = Counter(choose_version(weights, rng=rng) for _ in range(n))
    for v, w in weights.items():
        # 5 standard errors of a binomial proportion: essentially never flaky with a fixed seed anyway
        se = (w / 100 * (1 - w / 100) / n) ** 0.5
        assert abs(counts[v] / n - w / 100) < 5 * se


def test_sticky_assignment_is_deterministic_and_balanced():
    raw = {"v1": "90", "v2": "10"}
    first = [choose_version(raw, entity_id=f"user-{i}", model="churn") for i in range(20_000)]
    second = [choose_version(raw, entity_id=f"user-{i}", model="churn") for i in range(20_000)]
    assert first == second
    share_v2 = first.count("v2") / len(first)
    assert 0.09 < share_v2 < 0.11


def test_sticky_assignment_respects_split_changes_monotonically():
    # Raising v2 from 10% to 20% moves some users to v2 but never moves a v2 user back to v1.
    before = {i: choose_version({"v1": 90, "v2": 10}, entity_id=str(i), model="m") for i in range(5000)}
    after = {i: choose_version({"v1": 80, "v2": 20}, entity_id=str(i), model="m") for i in range(5000)}
    assert all(after[i] == "v2" for i, v in before.items() if v == "v2")


# --- block randomization (default router mode) ------------------------------------------------
@pytest.mark.parametrize("weights", [{"v1": 90, "v2": 10}, {"v1": 50, "v2": 50}, {"a": 33, "b": 33, "c": 34},
                                     {"v1": 99, "v2": 1}])
def test_every_aligned_block_of_100_is_exact(weights):
    for block in range(50):
        counts = Counter(choose_version(weights, model="churn", sequence=block * 100 + i) for i in range(1, 101))
        assert dict(counts) == {v: w for v, w in weights.items() if w}


def test_any_1000_consecutive_requests_within_2pct_at_90_10():
    weights = {"v1": 90, "v2": 10}
    seq = [choose_version(weights, model="churn", sequence=i) for i in range(1, 20_001)]
    worst = max(abs(seq[s:s + 1000].count("v2") / 1000 - 0.10) for s in range(0, 19_001, 7))
    assert worst <= 0.02


def test_block_assignment_is_shuffled_not_periodic():
    weights = {"v1": 50, "v2": 50}
    blocks = [tuple(choose_version(weights, model="m", sequence=b * 100 + i) for i in range(1, 101))
              for b in range(20)]
    assert len(set(blocks)) == 20  # each block has its own order
    first = blocks[0]
    assert first != ("v1",) * 50 + ("v2",) * 50  # not sorted runs
    # Within a block the sequence should look random: many switches between versions.
    switches = sum(a != b for a, b in itertools.pairwise(first))
    assert 30 < switches < 70


def test_block_permutation_depends_on_salt_and_model():
    w = {"v1": 50, "v2": 50}
    base = [choose_version(w, model="m", sequence=i) for i in range(1, 101)]
    assert base != [choose_version(w, model="m", sequence=i, salt="x") for i in range(1, 101)]
    assert base != [choose_version(w, model="other", sequence=i) for i in range(1, 101)]


def test_entity_takes_precedence_over_sequence():
    w = {"v1": 50, "v2": 50}
    got = {choose_version(w, entity_id="alice", model="m", sequence=i) for i in range(1, 200)}
    assert len(got) == 1
