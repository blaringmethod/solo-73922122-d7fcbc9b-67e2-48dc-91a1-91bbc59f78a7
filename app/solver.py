"""Exact solver for the blind-tasting redispatch.

Rules (full statement in README):

* two rounds, three cups per reviewer per round;
* each round is "two cups of one tea, one cup of the other" (the odd cup);
* a reviewer's odd tea and odd cup position must both change between rounds;
* in every round the odd cup sits at left / middle / right equally often;
* cups already on the tray are frozen where they are;
* only empty positions are poured, from the remaining tea of that round;
* among all admissible plans, minimise (a) the number of still-unfilled trays
  whose final cup order differs from the original order, then (b) the number
  of new cups that differ from the original at their position.

Why an exact DP is possible:

* because the odd tea changes between rounds, every reviewer is A-odd in
  exactly one round and B-odd in the other;
* the per-round remaining-tea limit only bounds how many reviewers may be
  A-odd in that round (A cups used = 2n - a_odd, of which placed_A are frozen);
* slot balance is a per-slot cardinality cap of n/3 on odd positions.

DP state: odd-slot counts for both rounds plus the number of round-1 A-odd
reviewers.  Everything else is fixed by the reviewer index, so the state space
is at most 5*5*5*5*13 regardless of n.  Ties are broken lexicographically on
the decision tuple, so output is deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Optional

A = "A"
B = "B"
SLOTS = (0, 1, 2)
TEAS = (A, B)
NoneTea = Optional[str]

# messages shared with solve_fast(), which must report the same reasons as the
# general solver for the same input
_DP_INFEASIBLE = "在已装盘、两轮换异款茶与杯位、每轮左右中均衡、余茶等约束下无可行解"
_BALANCE_INFEASIBLE = "左右中杯位均衡与余茶供应无法同时满足，无解"
_COMBO_CONFLICT = "{name} 的已装盘与“两轮异款茶、异杯位”规则冲突"


def other(tea: str) -> str:
    return B if tea == A else A


@dataclass(frozen=True)
class ReviewerCtx:
    name: str
    original: tuple[tuple[str, str, str], tuple[str, str, str]]
    placed: tuple[tuple[NoneTea, NoneTea, NoneTea], tuple[NoneTea, NoneTea, NoneTea]]


@dataclass(frozen=True)
class Result:
    feasible: bool
    message: Optional[str]
    plans: list[list[tuple[str, str, str]]]
    # per reviewer: (odd_slot_round1, odd_slot_round2, odd_tea_round1_is_A)
    choices: list[tuple[int, int, int]]
    changed_trays: int
    changed_cups: int
    kept_placed: int
    usage: list[dict[str, int]]


def _assign(odd_tea: str, odd_slot: int) -> tuple[str, str, str]:
    t = [other(odd_tea)] * 3
    t[odd_slot] = odd_tea
    return tuple(t)  # type: ignore[return-value]


def round1_is_full(reviewers: list[ReviewerCtx]) -> bool:
    """True when every cup of round 1 is already on its tray."""
    return all(
        t is not None for rv in reviewers for t in rv.placed[0]
    )


def solve_fast(
    reviewers: list[ReviewerCtx], remaining: list[dict[str, int]]
) -> Result:
    """Second-round-only solve for the "round 1 fully poured" situation.

    With round 1 frozen, each reviewer's round-1 odd tea and odd slot are
    fixed, so the round-2 odd tea is forced to be the other tea and only the
    round-2 odd slot is free.  That makes the problem a tiny assignment:
    spread the reviewers over the three round-2 slots (``n/3`` each, not
    repeating the round-1 slot, respecting frozen cups) while minimising
    ``(changed trays, changed cups)``.

    The DP here is the general DP with the round-1 choices fixed.  It visits
    the reviewers in the same order and applies the same lexicographic
    ``(cost, decision)`` tie-break, so whenever ``solve()`` would also have
    been used the cup order is identical.
    """
    n = len(reviewers)
    if n not in (6, 9, 12):
        return Result(False, "评审人数必须为 6、9 或 12", [], [], 0, 0, 0, [])
    if not round1_is_full(reviewers):
        # defensive: the fast lane is only meaningful with a frozen round 1
        return solve(reviewers, remaining)
    target = n // 3
    kept = sum(
        1 for rv in reviewers for rd in range(2) for t in rv.placed[rd] if t is not None
    )

    static = _static_precheck(reviewers, kept)
    if static is not None:
        return static

    # ---- round 1: already poured, verify it as-is -------------------------
    odd1: list[str] = []
    slot1: list[int] = []
    slot1_count = [0, 0, 0]
    for rv in reviewers:
        order = rv.placed[0]
        o1 = next(t for t in TEAS if order.count(t) == 1)
        s1 = order.index(o1)
        odd1.append(o1)
        slot1.append(s1)
        slot1_count[s1] += 1
    if any(c != target for c in slot1_count):
        return Result(
            False,
            f"第 1 轮异款杯位分布不均衡：左 {slot1_count[0]} 人、"
            f"中 {slot1_count[1]} 人、右 {slot1_count[2]} 人，应各 {target} 人",
            [], [], 0, 0, kept, [],
        )

    # ---- round 2: odd tea forced, odd slot to assign ----------------------
    # a2 is the number of round-2 A-odd reviewers; it is forced because every
    # reviewer must switch the odd tea.
    a2 = sum(1 for o in odd1 if o == B)
    placed_a2 = sum(1 for rv in reviewers for t in rv.placed[1] if t == A)
    unfilled2 = sum(1 for rv in reviewers for t in rv.placed[1] if t is None)
    rem_a, rem_b = remaining[1]["A"], remaining[1]["B"]
    poured_a = 2 * n - a2 - placed_a2
    poured_b = unfilled2 - poured_a
    if not (0 <= poured_a <= rem_a and 0 <= poured_b <= rem_b):
        return Result(
            False,
            f"第 2 轮余茶不足：按各人必须更换的异款茶需 A {poured_a} 杯、"
            f"B {poured_b} 杯，A 余 {rem_a} 杯、B 余 {rem_b} 杯",
            [], [], 0, 0, kept, [],
        )

    candidates: list[list[tuple[int, tuple[int, int]]]] = []
    for i, rv in enumerate(reviewers):
        o2 = other(odd1[i])
        here: list[tuple[int, tuple[int, int]]] = []
        for s2 in SLOTS:
            if s2 == slot1[i]:
                continue  # odd slot must change between rounds
            p2 = _assign(o2, s2)
            if any(
                pl is not None and pl != p2[j] for j, pl in enumerate(rv.placed[1])
            ):
                continue
            here.append((s2, _tray_cost(p2, rv.original[1], rv.placed[1])))
        if not here:
            return Result(
                False,
                _COMBO_CONFLICT.format(name=rv.name),
                [], [], 0, 0, kept, [],
            )
        candidates.append(here)

    # counts (slot 0, slot 1, slot 2) -> (cost, decision key so far)
    dp: dict[tuple[int, int, int], tuple[tuple[int, int], tuple[int, ...]]] = {
        (0, 0, 0): ((0, 0), ())
    }
    for here in candidates:
        ndp: dict[tuple[int, int, int], tuple[tuple[int, int], tuple[int, ...]]] = {}
        for (c0, c1, c2), (cost, key) in dp.items():
            for s2, (dt, dc) in here:
                n0, n1, n2 = c0 + (s2 == 0), c1 + (s2 == 1), c2 + (s2 == 2)
                if max(n0, n1, n2) > target:
                    continue
                ns = (n0, n1, n2)
                nc = (cost[0] + dt, cost[1] + dc)
                nk = key + (s2,)
                cur = ndp.get(ns)
                if cur is None or (nc, nk) < cur:
                    ndp[ns] = (nc, nk)
        dp = ndp
        if not dp:
            return Result(False, _DP_INFEASIBLE, [], [], 0, 0, kept, [])

    exact = (target, target, target)
    if exact not in dp:
        return Result(False, _BALANCE_INFEASIBLE, [], [], 0, 0, kept, [])
    _cost, key = dp[exact]

    plans: list[list[tuple[str, str, str]]] = []
    choices: list[tuple[int, int, int]] = []
    for i, rv in enumerate(reviewers):
        s2 = key[i]
        o1, s1 = odd1[i], slot1[i]
        plans.append(
            [tuple(rv.placed[0]), _assign(other(o1), s2)]  # type: ignore[list-item]
        )
        choices.append((s1, s2, 1 if o1 == A else 0))

    changed_trays, changed_cups, usage = _summarise(reviewers, plans, remaining)
    return Result(
        True, None, plans, choices, changed_trays, changed_cups, kept, usage
    )


def _tray_cost(
    order: tuple[str, str, str],
    original: tuple[str, str, str],
    placed: tuple[NoneTea, NoneTea, NoneTea],
) -> tuple[int, int]:
    """Return (tray_changed, changed_cups) for one tray.

    ``changed_cups`` counts positions that are still empty and now receive a
    tea different from the original plan at that position.  ``tray_changed``
    is 1 when the tray has at least one empty position and its final order
    differs from the original order; fully placed trays are frozen and were
    never "未装盘", so they never count toward the objective.
    """
    changed = sum(1 for i in SLOTS if placed[i] is None and order[i] != original[i])
    tray_changed = 1 if any(placed[i] is None for i in SLOTS) and order != original else 0
    return tray_changed, changed


def _static_precheck(reviewers: list[ReviewerCtx], kept: int) -> Optional[Result]:
    """Checks that depend only on the placed trays, shared by both lanes.

    They run before any lane-specific work, so an invalid already-poured tray
    is reported the same way whichever lane handles the request.
    """
    # each frozen tray must be extendable to "two same, one odd"
    for rv in reviewers:
        for rd in range(2):
            filled = [t for t in rv.placed[rd] if t is not None]
            if len(filled) == 3 and len(set(filled)) == 1:
                return Result(
                    False,
                    f"{rv.name} 第 {rd + 1} 轮已装盘三杯同款，凑不成两同款一异款",
                    [], [], 0, 0, kept, [],
                )
        # a fully placed reviewer leaves no freedom: its two rounds must
        # already satisfy "odd tea and odd slot both change"
        if all(t is not None for t in rv.placed[0]) and all(
            t is not None for t in rv.placed[1]
        ):
            o1 = next(t for t in TEAS if rv.placed[0].count(t) == 1)
            o2 = next(t for t in TEAS if rv.placed[1].count(t) == 1)
            s1, s2 = rv.placed[0].index(o1), rv.placed[1].index(o2)
            if o1 == o2 or s1 == s2:
                return Result(
                    False,
                    f"{rv.name} 两轮均已装盘，但异款茶或异款杯位没有更换，"
                    "与规则冲突且无法再调整",
                    [], [], 0, 0, kept, [],
                )
    return None


def _summarise(
    reviewers: list[ReviewerCtx],
    plans: list[list[tuple[str, str, str]]],
    remaining: list[dict[str, int]],
) -> tuple[int, int, list[dict[str, int]]]:
    """(changed_trays, changed_cups, usage) for a finished plan."""
    changed_trays = 0
    changed_cups = 0
    for rv, pp in zip(reviewers, plans):
        for rd in range(2):
            ct, cc = _tray_cost(pp[rd], rv.original[rd], rv.placed[rd])
            changed_trays += ct
            changed_cups += cc

    usage = []
    for rd in range(2):
        pa = sum(
            1
            for rv, pp in zip(reviewers, plans)
            for i in SLOTS
            if rv.placed[rd][i] is None and pp[rd][i] == A
        )
        pb = sum(
            1
            for rv, pp in zip(reviewers, plans)
            for i in SLOTS
            if rv.placed[rd][i] is None and pp[rd][i] == B
        )
        usage.append(
            {
                "round": rd + 1,
                "poured_A": pa,
                "poured_B": pb,
                "remaining_A": remaining[rd]["A"] - pa,
                "remaining_B": remaining[rd]["B"] - pb,
            }
        )
    return changed_trays, changed_cups, usage


def _combo_options(rv: ReviewerCtx) -> list[tuple[int, int, int, tuple[int, int]]]:
    """Admissible (slot1, slot2, x, cost) for one reviewer.

    ``x`` is 1 when the round-1 odd tea is A; round 2 is then B-odd, and vice
    versa.  ``cost`` is (changed_trays, changed_cups) over both rounds.
    Frozen cups must match the proposed tray exactly.
    """
    out: list[tuple[int, int, int, tuple[int, int]]] = []
    orig1, orig2 = rv.original
    placed1, placed2 = rv.placed
    for o1, s1, s2 in product(TEAS, SLOTS, SLOTS):
        if s1 == s2:
            continue  # odd slot must change between rounds
        o2 = other(o1)  # odd tea must change between rounds
        p1 = _assign(o1, s1)
        p2 = _assign(o2, s2)
        if any(pl is not None and pl != p1[i] for i, pl in enumerate(placed1)):
            continue
        if any(pl is not None and pl != p2[i] for i, pl in enumerate(placed2)):
            continue
        t1, d1 = _tray_cost(p1, orig1, placed1)
        t2, d2 = _tray_cost(p2, orig2, placed2)
        out.append((s1, s2, 1 if o1 == A else 0, (t1 + t2, d1 + d2)))
    return out


def _valid_a_odd(
    n: int, placed_a: int, unfilled: int, rem_a: int, rem_b: int
) -> list[int]:
    """All possible counts of A-odd reviewers in one round.

    A cups used in the round are ``2n - a_odd``; ``placed_a`` of them are
    frozen, so A is poured at ``2n - a_odd - placed_a`` empty positions and B
    at the remaining ``unfilled - (2n - a_odd - placed_a)`` ones.  Both counts
    must be non-negative and within the remaining supply.
    """
    valid = []
    for a_odd in range(n + 1):
        poured_a = 2 * n - a_odd - placed_a
        poured_b = unfilled - poured_a
        if 0 <= poured_a <= rem_a and 0 <= poured_b <= rem_b:
            valid.append(a_odd)
    return valid


def solve(reviewers: list[ReviewerCtx], remaining: list[dict[str, int]]) -> Result:
    n = len(reviewers)
    if n not in (6, 9, 12):
        return Result(False, "评审人数必须为 6、9 或 12", [], [], 0, 0, 0, [])
    target = n // 3
    kept = sum(
        1 for rv in reviewers for rd in range(2) for t in rv.placed[rd] if t is not None
    )

    static = _static_precheck(reviewers, kept)
    if static is not None:
        return static

    bounds: list[tuple[int, int]] = []
    for rd in range(2):
        placed_a = sum(1 for rv in reviewers for t in rv.placed[rd] if t == A)
        unfilled = sum(1 for rv in reviewers for t in rv.placed[rd] if t is None)
        rem_a, rem_b = remaining[rd]["A"], remaining[rd]["B"]
        valid = _valid_a_odd(n, placed_a, unfilled, rem_a, rem_b)
        if not valid:
            return Result(
                False,
                f"第 {rd + 1} 轮余茶不足：空位 {unfilled} 个，"
                f"A 余 {rem_a} 杯、B 余 {rem_b} 杯，倒不满",
                [], [], 0, 0, kept, [],
            )
        bounds.append((valid[0], valid[-1]))

    combos = [_combo_options(rv) for rv in reviewers]
    for i, cs in enumerate(combos):
        if not cs:
            return Result(
                False,
                _COMBO_CONFLICT.format(name=reviewers[i].name),
                [], [], 0, 0, kept, [],
            )

    State = tuple[int, int, int, int, int]
    init: State = (0, 0, 0, 0, 0)
    dp: dict[State, tuple[tuple[int, int], tuple]] = {init: ((0, 0), ())}
    for k, cs in enumerate(combos):
        ndp: dict[State, tuple[tuple[int, int], tuple]] = {}
        for (c10, c11, c20, c21, a1), (cost, key) in dp.items():
            c12 = k - c10 - c11
            c22 = k - c20 - c21
            for s1, s2, x, rc in cs:
                n10, n11, n12 = c10 + (s1 == 0), c11 + (s1 == 1), c12 + (s1 == 2)
                n20, n21, n22 = c20 + (s2 == 0), c21 + (s2 == 1), c22 + (s2 == 2)
                if max(n10, n11, n12, n20, n21, n22) > target:
                    continue
                ns: State = (n10, n11, n20, n21, a1 + x)
                nc = (cost[0] + rc[0], cost[1] + rc[1])
                nk = key + ((s1, s2, x),)
                cur = ndp.get(ns)
                if cur is None or (nc, nk) < cur:
                    ndp[ns] = (nc, nk)
        dp = ndp
        if not dp:
            return Result(False, _DP_INFEASIBLE, [], [], 0, 0, kept, [])

    lo1, hi1 = bounds[0]
    lo2, hi2 = bounds[1]
    best = None
    for (c10, c11, c20, c21, a1), val in dp.items():
        c12, c22 = n - c10 - c11, n - c20 - c21
        if (c10, c11, c12) != (target, target, target):
            continue
        if (c20, c21, c22) != (target, target, target):
            continue
        if not (lo1 <= a1 <= hi1 and lo2 <= n - a1 <= hi2):
            continue
        if best is None or val < best[0]:
            best = (val, a1)
    if best is None:
        return Result(False, _BALANCE_INFEASIBLE, [], [], 0, 0, kept, [])

    (cost, key), _a1 = best
    plans: list[list[tuple[str, str, str]]] = []
    choices: list[tuple[int, int, int]] = []
    for rv, (s1, s2, x) in zip(reviewers, key):
        o1 = A if x else B
        plans.append([_assign(o1, s1), _assign(other(o1), s2)])
        choices.append((s1, s2, x))

    changed_trays, changed_cups, usage = _summarise(reviewers, plans, remaining)
    return Result(
        True, None, plans, choices, changed_trays, changed_cups, kept, usage
    )
