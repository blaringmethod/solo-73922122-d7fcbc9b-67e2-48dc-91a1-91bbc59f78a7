"""Tests for the redispatch solver and API.

Run with:  python -m pytest -q
"""
from __future__ import annotations

import itertools
import random

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import PlanRequest
from app.solver import (
    A,
    B,
    ReviewerCtx,
    SLOTS,
    _assign,
    _tray_cost,
    other,
    solve,
    solve_fast,
)

client = TestClient(app)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def payload(orig, placed, remaining=None):
    """Build a request body from per-reviewer (round1, round2) pairs."""
    remaining = remaining or [{"A": 99, "B": 99}, {"A": 99, "B": 99}]
    return {
        "remaining": remaining,
        "reviewers": [
            {
                "name": f"R{i + 1}",
                "original": [list(op[0]), list(op[1])],
                "placed": [list(pp[0]), list(pp[1])],
            }
            for i, (op, pp) in enumerate(zip(orig, placed))
        ],
    }


def repeated(item, n):
    return [item for _ in range(n)]


def check_plan_shape(data):
    """Assert every hard rule on an API response and return the parsed plans."""
    plans = []
    for rv in data["reviewers"]:
        r1, r2 = rv["rounds"][0], rv["rounds"][1]
        o1, o2 = r1["order"], r2["order"]
        assert sorted(o1) in (["A", "A", "B"], ["A", "B", "B"])
        assert sorted(o2) in (["A", "A", "B"], ["A", "B", "B"])
        assert r1["odd_tea"] != r2["odd_tea"], "odd tea must change"
        assert r1["odd_slot"] != r2["odd_slot"], "odd slot must change"
        # the reported odd tea/slot really describe the tray
        for rd in range(2):
            rnd = rv["rounds"][rd]
            assert rnd["order"].count(rnd["odd_tea"]) == 1
            assert rnd["order"][rnd["odd_slot"]] == rnd["odd_tea"]
        # frozen cups are kept verbatim
        for rd in range(2):
            for i in SLOTS:
                p = rv["placed"][rd][i]
                if p is not None:
                    assert rv["rounds"][rd]["order"][i] == p
        plans.append((o1, o2))
    n = len(plans)
    for rd in range(2):
        for slot in range(3):
            odd = sum(
                1
                for p in plans
                if p[rd][slot] == next(t for t in ("A", "B") if p[rd].count(t) == 1)
            )
            assert odd == n // 3, f"round {rd + 1} slot {slot} imbalance"
    return plans


def verify_usage(data):
    """Reported usage matches the plan and never exceeds the supply."""
    payload_remaining = data["usage"]
    assert len(payload_remaining) == 2
    for rd in range(2):
        u = data["usage"][rd]
        poured_a = sum(
            1
            for rv in data["reviewers"]
            for i in range(3)
            if rv["placed"][rd][i] is None and rv["rounds"][rd]["order"][i] == "A"
        )
        poured_b = sum(
            1
            for rv in data["reviewers"]
            for i in range(3)
            if rv["placed"][rd][i] is None and rv["rounds"][rd]["order"][i] == "B"
        )
        assert (u["poured_A"], u["poured_B"]) == (poured_a, poured_b)
        assert u["remaining_A"] >= 0 and u["remaining_B"] >= 0


# --------------------------------------------------------------------------
# solver: exactness against brute force
# --------------------------------------------------------------------------
def brute_force(reviewers, remaining):
    n = len(reviewers)
    opts = []
    for rv in reviewers:
        here = []
        for o1, s1, s2 in itertools.product((A, B), SLOTS, SLOTS):
            if s1 == s2:
                continue
            p1, p2 = _assign(o1, s1), _assign(other(o1), s2)
            if any(pl is not None and pl != p1[i] for i, pl in enumerate(rv.placed[0])):
                continue
            if any(pl is not None and pl != p2[i] for i, pl in enumerate(rv.placed[1])):
                continue
            t1, d1 = _tray_cost(p1, rv.original[0], rv.placed[0])
            t2, d2 = _tray_cost(p2, rv.original[1], rv.placed[1])
            here.append((o1, s1, s2, t1 + t2, d1 + d2))
        opts.append(here)
    best = None
    for combo in itertools.product(*opts):
        if any(
            [sum(1 for c in combo if (c[1], c[2])[rd] == s) for s in SLOTS]
            != [n // 3] * 3
            for rd in range(2)
        ):
            continue
        a1 = sum(1 for c in combo if c[0] == A)
        a2 = n - a1
        placed_a1 = sum(1 for rv in reviewers for t in rv.placed[0] if t == A)
        placed_a2 = sum(1 for rv in reviewers for t in rv.placed[1] if t == A)
        unfilled1 = sum(1 for rv in reviewers for t in rv.placed[0] if t is None)
        unfilled2 = sum(1 for rv in reviewers for t in rv.placed[1] if t is None)
        pa1, pa2 = 2 * n - a1 - placed_a1, 2 * n - a2 - placed_a2
        pb1, pb2 = unfilled1 - pa1, unfilled2 - pa2
        if not (
            0 <= pa1 <= remaining[0]["A"]
            and 0 <= pb1 <= remaining[0]["B"]
            and 0 <= pa2 <= remaining[1]["A"]
            and 0 <= pb2 <= remaining[1]["B"]
        ):
            continue
        cost = (sum(c[3] for c in combo), sum(c[4] for c in combo))
        if best is None or cost < best:
            best = cost
    return best


def random_case(rng, n=6):
    revs = []
    for i in range(n):
        o1 = tuple(rng.choice("AB") for _ in range(3))
        if o1.count("A") not in (1, 2):
            o1 = ("A", "A", "B")
        o2 = tuple(rng.choice("AB") for _ in range(3))
        if o2.count("A") not in (1, 2):
            o2 = ("A", "B", "B")

        def make(o):
            k = rng.randint(0, 3)
            out = []
            for j in range(3):
                if j >= k:
                    out.append(None)
                elif rng.random() < 0.85:
                    out.append(o[j])
                else:
                    out.append(other(o[j]))
            return tuple(out)

        revs.append(ReviewerCtx(f"R{i}", (o1, o2), (make(o1), make(o2))))
    rem = [{"A": rng.randint(0, 18), "B": rng.randint(0, 18)} for _ in range(2)]
    return revs, rem


@pytest.mark.parametrize("seed", range(16))
def test_solver_matches_brute_force(seed):
    rng = random.Random(seed)
    for _ in range(5):
        revs, rem = random_case(rng)
        result = solve(revs, rem)
        expected = brute_force(revs, rem)
        if expected is None:
            assert not result.feasible
        else:
            assert result.feasible, result.message
            assert (result.changed_trays, result.changed_cups) == expected


# --------------------------------------------------------------------------
# API behaviour
# --------------------------------------------------------------------------
# balanced originals: odd B in round 1 and odd A in round 2, two reviewers at
# each slot in each round, so the identity plan is admissible.
BALANCED = [
    # r1 odd B at slot 0, r2 odd A at slot 1
    [("B", "A", "A"), ("B", "A", "B")],
    [("B", "A", "A"), ("B", "A", "B")],
    # r1 odd B at slot 1, r2 odd A at slot 2
    [("A", "B", "A"), ("B", "B", "A")],
    [("A", "B", "A"), ("B", "B", "A")],
    # r1 odd B at slot 2, r2 odd A at slot 0
    [("A", "A", "B"), ("A", "B", "B")],
    [("A", "A", "B"), ("A", "B", "B")],
]
ORIG = [("A", "A", "B"), ("B", "A", "B")]
EMPTY = [(None, None, None), (None, None, None)]


def test_plan_empty_trays_six_nine_twelve():
    for n in (6, 9, 12):
        r = client.post("/plan", json=payload(repeated(ORIG, n), repeated(EMPTY, n)))
        assert r.status_code == 200
        data = r.json()
        assert data["feasible"], data["message"]
        check_plan_shape(data)
        verify_usage(data)
        assert data["kept_placed_cups"] == 0
        assert len(data["reviewers"]) == n


def test_identity_plan_when_original_already_balanced():
    # with these originals the original order itself is admissible, so the
    # optimal objective is zero changed trays
    data = client.post(
        "/plan", json=payload(BALANCED, repeated(EMPTY, 6))
    ).json()
    assert data["feasible"], data["message"]
    check_plan_shape(data)
    assert data["changed_trays"] == 0
    assert data["changed_poured_cups"] == 0
    for rv in data["reviewers"]:
        assert rv["rounds"][0]["order"] == rv["original"][0]
        assert rv["rounds"][1]["order"] == rv["original"][1]


def test_placed_cups_are_kept_verbatim():
    placed = [("A", None, None), (None, "B", None)]
    r = client.post("/plan", json=payload(repeated(ORIG, 6), repeated(placed, 6)))
    data = r.json()
    assert data["feasible"], data["message"]
    check_plan_shape(data)
    verify_usage(data)
    for rv in data["reviewers"]:
        assert rv["rounds"][0]["order"][0] == "A"
        assert rv["rounds"][1]["order"][1] == "B"
    assert data["kept_placed_cups"] == 12


def test_fully_placed_trays_frozen_and_not_counted():
    # the first reviewer is completely placed and differs from the original
    # sheet; it must be kept and excluded from the tray objective
    body = payload(repeated(ORIG, 6), repeated(EMPTY, 6))
    body["reviewers"][0]["placed"] = [["B", "A", "A"], ["B", "A", "B"]]
    data = client.post("/plan", json=body).json()
    assert data["feasible"], data["message"]
    check_plan_shape(data)
    assert data["reviewers"][0]["rounds"][0]["order"] == ["B", "A", "A"]
    assert data["reviewers"][0]["rounds"][1]["order"] == ["B", "A", "B"]
    assert data["reviewers"][0]["rounds"][0]["differs_from_original"] is True
    assert data["kept_placed_cups"] == 6
    # only the five replanned trays can contribute
    assert data["changed_trays"] <= 10


def test_all_placed_needs_no_tea():
    body = payload(BALANCED, BALANCED)
    body["remaining"] = [{"A": 0, "B": 0}, {"A": 0, "B": 0}]
    data = client.post("/plan", json=body).json()
    assert data["feasible"], data["message"]
    assert data["kept_placed_cups"] == 36
    assert all(u["poured_A"] == 0 and u["poured_B"] == 0 for u in data["usage"])


def test_missing_cups_reported_infeasible():
    # a tray frozen with three identical cups cannot be "two same, one odd"
    body = payload(repeated(ORIG, 6), repeated(EMPTY, 6))
    body["reviewers"][0]["placed"] = [["A", "A", "A"], [None, None, None]]
    data = client.post("/plan", json=body).json()
    assert data["feasible"] is False
    assert "同款" in data["message"]


def test_fully_placed_conflict_is_infeasible():
    # frozen trays where the odd tea does not change between rounds
    body = payload(repeated(ORIG, 6), repeated(EMPTY, 6))
    body["reviewers"][0]["placed"] = [["B", "A", "A"], ["B", "A", "A"]]
    data = client.post("/plan", json=body).json()
    assert data["feasible"] is False
    assert "已装盘" in data["message"]


def test_short_tea_supply_reports_no_solution():
    # 18 empty positions but only 12 cups are left in round 1
    body = payload(
        repeated(ORIG, 6),
        repeated(EMPTY, 6),
        [{"A": 6, "B": 6}, {"A": 99, "B": 99}],
    )
    data = client.post("/plan", json=body).json()
    assert data["feasible"] is False
    assert "余茶不足" in data["message"]

    # exactly 9 A and 9 B in round 1 is enough
    body = payload(
        repeated(ORIG, 6),
        repeated(EMPTY, 6),
        [{"A": 9, "B": 9}, {"A": 99, "B": 99}],
    )
    data = client.post("/plan", json=body).json()
    assert data["feasible"] is True
    verify_usage(data)
    assert data["usage"][0]["remaining_A"] == 0
    assert data["usage"][0]["remaining_B"] == 0


def test_bad_roster_size_is_422():
    body = payload(repeated(ORIG, 5), repeated(EMPTY, 5))
    assert client.post("/plan", json=body).status_code == 422


def test_malformed_round_is_422():
    body = payload(repeated(ORIG, 6), repeated(EMPTY, 6))
    body["reviewers"][0]["original"][0] = ["A", "A", "A"]
    assert client.post("/plan", json=body).status_code == 422
    body = payload(repeated(ORIG, 6), repeated(EMPTY, 6))
    body["reviewers"][0]["placed"][0] = ["A", None]
    assert client.post("/plan", json=body).status_code == 422


def test_documented_examples_behave_as_documented():
    examples = PlanRequest.model_config["json_schema_extra"]["examples"]
    ok = client.post("/plan", json=examples[0]["value"]).json()
    assert ok["feasible"] is True, ok["message"]
    check_plan_shape(ok)
    verify_usage(ok)

    missing = client.post("/plan", json=examples[1]["value"]).json()
    assert missing["feasible"] is False
    assert "余茶不足" in missing["message"]


def test_docs_available():
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}


# --------------------------------------------------------------------------
# fast lane: first round already fully poured
# --------------------------------------------------------------------------
def fast_fixture():
    """Six reviewers whose round-1 trays are complete and balanced, with
    round-2 odd teas forced to switch; round-2 originals are already legal."""
    odd1 = ["A", "B", "A", "B", "A", "B"]
    rows = []
    for i, o1 in enumerate(odd1):
        s1 = i % 3
        p1 = _assign(o1, s1)
        o2 = other(o1)
        rows.append((p1, _assign(o2, (s1 + 1) % 3)))
    return rows


def fast_body(rows, rem, placed2=None):
    return {
        "remaining": rem,
        "reviewers": [
            {
                "name": f"R{i + 1}",
                "original": [list(o1), list(o2)],
                "placed": [
                    list(o1),
                    [None, None, None]
                    if placed2 is None or placed2[i] is None
                    else list(placed2[i]),
                ],
            }
            for i, (o1, o2) in enumerate(rows)
        ],
    }


def ctxs_from_body(body):
    return [
        ReviewerCtx(
            rv["name"],
            (tuple(rv["original"][0]), tuple(rv["original"][1])),
            (tuple(rv["placed"][0]), tuple(rv["placed"][1])),
        )
        for rv in body["reviewers"]
    ]


def test_fast_lane_serves_full_first_round():
    rows = fast_fixture()
    body = fast_body(rows, [{"A": 0, "B": 0}, {"A": 9, "B": 9}])
    data = client.post("/plan", json=body).json()
    assert data["feasible"], data["message"]
    check_plan_shape(data)
    verify_usage(data)
    assert data["usage"][0]["poured_A"] == 0
    assert data["usage"][0]["poured_B"] == 0
    assert data["kept_placed_cups"] == 18
    # round 1 is reported exactly as it was poured
    for rv in data["reviewers"]:
        assert rv["rounds"][0]["order"] == rv["placed"][0]
    assert data["changed_trays"] == 0


def _fast_random_case(rng):
    n = rng.choice((6, 9, 12))
    slots = [i % 3 for i in range(n)]
    rng.shuffle(slots)
    teas = ["A"] * (n // 2) + ["B"] * (n - n // 2)
    rng.shuffle(teas)
    ctxs = []
    for i in range(n):
        s1 = slots[i]
        o1 = teas[i]
        p1 = _assign(o1, s1)
        o2 = other(o1)
        orig2 = _assign(o2, rng.choice([s for s in SLOTS if s != s1]))
        k = rng.randint(0, 3)
        placed2 = tuple(orig2[j] if j < k else None for j in range(3))
        ctxs.append(ReviewerCtx(f"R{i}", (p1, orig2), (p1, placed2)))
    rem = [
        {"A": rng.randint(0, 30), "B": rng.randint(0, 30)},
        {"A": rng.randint(0, 30), "B": rng.randint(0, 30)},
    ]
    return ctxs, rem


def test_fast_lane_matches_regular_solver_exactly():
    rng = random.Random(2024)
    checked = 0
    for _ in range(80):
        ctxs, rem = _fast_random_case(rng)
        general = solve(ctxs, rem)
        fast = solve_fast(ctxs, rem)
        assert general.feasible == fast.feasible
        if general.feasible:
            assert fast.plans == general.plans
            assert (fast.changed_trays, fast.changed_cups) == (
                general.changed_trays,
                general.changed_cups,
            )
            assert fast.usage == general.usage
            checked += 1
    assert checked > 10


def test_fast_lane_reports_round_two_shortage():
    rows = fast_fixture()
    body = fast_body(rows, [{"A": 0, "B": 0}, {"A": 8, "B": 9}])
    data = client.post("/plan", json=body).json()
    assert data["feasible"] is False
    assert "第 2 轮余茶不足" in data["message"]
    assert "需 A 9 杯、B 9 杯" in data["message"]
    assert data["reviewers"] == []


def test_fast_lane_reports_unbalanced_first_round():
    rows = [(_assign(o1, 1), _assign(other(o1), 2)) for o1 in ["A"] * 3 + ["B"] * 3]
    rem = [{"A": 0, "B": 0}, {"A": 9, "B": 9}]
    ctxs = ctxs_from_body(fast_body(rows, rem))
    result = solve_fast(ctxs, rem)
    assert result.feasible is False
    assert "第 1 轮异款杯位分布不均衡" in result.message


def test_fast_lane_respects_frozen_round_two_cups():
    rows = fast_fixture()
    placed2 = [(rows[i][1][0], None, None) for i in range(6)]
    body = fast_body(rows, [{"A": 0, "B": 0}, {"A": 99, "B": 99}], placed2)
    data = client.post("/plan", json=body).json()
    assert data["feasible"], data["message"]
    check_plan_shape(data)
    verify_usage(data)
    for rv in data["reviewers"]:
        assert rv["rounds"][1]["order"][0] == rv["placed"][1][0]


def test_fast_lane_never_reuses_first_round_odd_slot():
    rows = fast_fixture()
    ctxs = ctxs_from_body(fast_body(rows, [{"A": 0, "B": 0}, {"A": 99, "B": 99}]))
    result = solve_fast(ctxs, [{"A": 0, "B": 0}, {"A": 99, "B": 99}])
    assert result.feasible
    for s1, s2, _x in result.choices:
        assert s1 != s2


def test_fast_lane_infeasible_keeps_response_shape():
    # round 2 frozen as A,A,A for one reviewer: cannot be "two same, one odd"
    rows = fast_fixture()
    body = fast_body(rows, [{"A": 0, "B": 0}, {"A": 99, "B": 99}])
    body["reviewers"][0]["placed"][1] = ["A", "A", "A"]
    data = client.post("/plan", json=body).json()
    assert data["feasible"] is False
    assert "同款" in data["message"]
    assert data["reviewers"] == [] and data["usage"] == []
    assert data["changed_trays"] == 0 and data["changed_poured_cups"] == 0


def test_fast_lane_infeasible_skips_a_round_two_conflict():
    # freeze round 2 so neither free slot can host the forced odd tea
    rows = fast_fixture()
    o2 = rows[0][1]
    # reviewer 0's round-1 odd is A (slot 0), so round 2 is B-odd; freeze both
    # non-slot-0 cups as B so slot 0 is the only legal odd slot, which is
    # forbidden because round 1 put the odd cup there too
    ctx = ReviewerCtx("R1", (rows[0][0], o2), (rows[0][0], ("B", None, None)))
    others = ctxs_from_body(fast_body(rows, [{"A": 0, "B": 0}, {"A": 99, "B": 99}]))[1:]
    result = solve_fast([ctx] + others, [{"A": 0, "B": 0}, {"A": 99, "B": 99}])
    assert result.feasible is False
    assert "R1" in result.message and "冲突" in result.message
    assert result.plans == [] and result.usage == []


def _odd(order):
    return next(t for t in ("A", "B") if order.count(t) == 1)


# --------------------------------------------------------------------------
# concurrency: one solve per lane, fast lane never queues behind regular
# --------------------------------------------------------------------------
def test_lane_limits_and_independence(monkeypatch):
    """A slow regular solve must not delay a fast request.

    ``solve`` and ``solve_fast`` are wrapped so the test can observe how many
    calls of each kind are in flight; the regular call is held on an event
    until the fast request has finished.
    """
    import threading
    import time

    import app.main as main_mod

    lock = threading.Lock()
    state = {"regular": 0, "fast": 0, "regular_peak": 0, "fast_peak": 0}
    release_regular = threading.Event()

    real_solve = main_mod.solve
    real_fast = main_mod.solve_fast

    def slow_regular(ctxs, remaining):
        with lock:
            state["regular"] += 1
            state["regular_peak"] = max(state["regular_peak"], state["regular"])
        try:
            release_regular.wait(timeout=10)
            time.sleep(0.05)
            return real_solve(ctxs, remaining)
        finally:
            with lock:
                state["regular"] -= 1

    def tracked_fast(ctxs, remaining):
        with lock:
            state["fast"] += 1
            state["fast_peak"] = max(state["fast_peak"], state["fast"])
        try:
            time.sleep(0.05)
            return real_fast(ctxs, remaining)
        finally:
            with lock:
                state["fast"] -= 1

    monkeypatch.setattr(main_mod, "solve", slow_regular)
    monkeypatch.setattr(main_mod, "solve_fast", tracked_fast)

    reg_body = payload(repeated(ORIG, 6), repeated(EMPTY, 6),
                       [{"A": 99, "B": 99}, {"A": 99, "B": 99}])
    rows = fast_fixture()
    fast_req = fast_body(rows, [{"A": 0, "B": 0}, {"A": 9, "B": 9}])

    results: dict[str, object] = {}

    def run_regular(tag):
        results[tag] = client.post("/plan", json=reg_body)

    def run_fast(tag):
        results[tag] = client.post("/plan", json=fast_req)

    t1 = threading.Thread(target=run_regular, args=("reg1",))
    t1.start()
    # wait until the first regular solve is inside the lane
    deadline = time.time() + 5
    while state["regular"] < 1 and time.time() < deadline:
        time.sleep(0.01)
    assert state["regular"] == 1

    t2 = threading.Thread(target=run_regular, args=("reg2",))
    t2.start()
    # let the second regular request queue behind the first
    time.sleep(0.15)

    t3 = threading.Thread(target=run_fast, args=("fast",))
    t3.start()
    t3.join(timeout=5)
    # the fast request completed while the regular lane is still blocked
    assert "fast" in results
    assert results["fast"].json()["feasible"] is True
    assert state["regular"] == 1, "regular lane must run one solve at a time"

    release_regular.set()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert results["reg1"].json()["feasible"] is True
    assert results["reg2"].json()["feasible"] is True
    assert state["regular_peak"] == 1
    assert state["fast_peak"] == 1
