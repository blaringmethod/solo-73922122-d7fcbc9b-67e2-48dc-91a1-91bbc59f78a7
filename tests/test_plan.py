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
from app.solver import A, B, ReviewerCtx, SLOTS, _assign, _tray_cost, other, solve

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
