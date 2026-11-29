"""Traffic-split version selection (pure functions, unit-tested in isolation).

Three assignment modes:

* ``block`` (default) - *permuted-block randomization*. Requests to a model are numbered by a
  shared Redis counter. Each block of 100 consecutive numbers gets a pseudo-random permutation of
  the 100 weight "slots", so every aligned block of 100 requests matches the configured weights
  exactly while the version a given request gets remains unpredictable and independent of its
  content (no bias for the A/B test). Pure independent random choice cannot meet the "within 2% over
  1,000 requests" target reliably: at 90/10 the standard deviation of the v2 share is ~0.95 pp, so
  it misses ~3.5% of the time. The counter shares a Redis round trip with the split read, so this
  costs no extra latency, and because the counter is shared, it holds across router replicas.
* ``random`` - independent weighted random choice per request (the proposal's original design).
* sticky - when the client sends ``X-Entity-ID``, a hash of (model, entity) picks the version, so
  one user always sees the same variant (user-level experiments). Takes precedence over the above.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping
from functools import lru_cache

BLOCK_SIZE = 100


class NoRoutableVersion(Exception):
    """The split exists but no version has a positive weight (or the split is malformed)."""


def parse_weights(raw: Mapping[str, str | int]) -> list[tuple[str, int]]:
    """Redis hash -> sorted [(version, weight)] with only positive weights.

    Sorting makes selection deterministic for a given draw regardless of hash ordering. Malformed
    (non-integer or negative) weights are rejected rather than silently skipped, because the
    management API is the only writer and a bad value means something is wrong.
    """
    out: list[tuple[str, int]] = []
    for version, value in raw.items():
        try:
            w = int(value)
        except (TypeError, ValueError) as exc:
            raise NoRoutableVersion(f"invalid weight {value!r} for {version}") from exc
        if w < 0:
            raise NoRoutableVersion(f"negative weight for {version}")
        if w > 0:
            out.append((version, w))
    if not out:
        raise NoRoutableVersion("no version has a positive weight")
    out.sort()
    return out


def pick(weights: list[tuple[str, int]], u: float) -> str:
    """Map a draw ``u`` in [0, 1) onto the cumulative weights."""
    if not 0.0 <= u < 1.0:
        raise ValueError("u must be in [0, 1)")
    total = sum(w for _, w in weights)
    target = u * total
    cumulative = 0
    for version, w in weights:
        cumulative += w
        if target < cumulative:
            return version
    return weights[-1][0]  # unreachable for u < 1; guards float rounding


@lru_cache(maxsize=256)
def _block_permutation(model: str, block: int, salt: str) -> tuple[int, ...]:
    seed = int.from_bytes(hashlib.sha256(f"{salt}\x00{model}\x00{block}".encode()).digest()[:8], "big")
    perm = list(range(BLOCK_SIZE))
    random.Random(seed).shuffle(perm)
    return tuple(perm)


def block_draw(model: str, sequence: int, salt: str = "") -> float:
    """The ``u`` for request number ``sequence`` (1-based, from Redis INCR) under block randomization.

    Slot k of a block maps to u = (k + 0.5) / 100, so with weights summing to 100, exactly ``w``
    of the 100 slots fall in a version's interval of width ``w``.
    """
    block, slot = divmod(sequence - 1, BLOCK_SIZE)
    return (_block_permutation(model, block, salt)[slot] + 0.5) / BLOCK_SIZE


def entity_draw(model: str, entity_id: str) -> float:
    digest = hashlib.sha256(f"{model}\x00{entity_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def choose_version(
    raw: Mapping[str, str | int],
    entity_id: str | None = None,
    model: str = "",
    rng: random.Random | None = None,
    sequence: int | None = None,
    salt: str = "",
) -> str:
    """Pick a version; versions with weight 0 are never chosen.

    Precedence: ``entity_id`` (sticky) > ``sequence`` (block randomization) > independent random.
    """
    weights = parse_weights(raw)
    if entity_id is not None:
        u = entity_draw(model, entity_id)
    elif sequence is not None:
        u = block_draw(model, sequence, salt)
    else:
        u = (rng or random).random()
    return pick(weights, u)
