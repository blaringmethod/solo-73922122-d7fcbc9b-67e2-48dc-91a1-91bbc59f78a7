"""FastAPI application: POST /plan returns the redispatch sheet.

Two solve lanes share nothing but the request models:

* the **fast lane** handles requests whose first round is already fully
  poured -- only the round-2 odd slots are left to assign;
* the **regular lane** runs the exact DP over both rounds.

Each lane runs at most one solve at a time in its own single-worker
executor.  Because the queues are separate, a fast request never waits behind
a regular solve that is running or queued.
"""
import asyncio
import atexit
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from .models import (
    PlanRequest,
    PlanResponse,
    ReviewerPlan,
    RoundPlan,
    RoundUsage,
)
from .solver import ReviewerCtx, Result, round1_is_full, solve, solve_fast

# One worker each: the executor queue enforces "at most one solve per lane",
# and the two lanes never block each other.  ``_executor`` is guarded because
# it may be called by several requests at once; ``dict.setdefault`` would still
# be atomic but would build (and leak) a pool per racing call.
_executor_lock = threading.Lock()
_executors: dict[str, ThreadPoolExecutor] = {}


def _executor(lane: str) -> ThreadPoolExecutor:
    with _executor_lock:
        pool = _executors.get(lane)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"plan-{lane}")
            _executors[lane] = pool
        return pool


@atexit.register
def _shutdown_executors() -> None:
    for pool in _executors.values():
        pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="盲评配盘改配服务",
    description=(
        "按已装盘的实际杯序与每轮余茶，重排两轮配盘单。\n\n"
        "**硬约束**\n"
        "- 每人每轮三杯：两杯同款、一杯异款；\n"
        "- 同一人两轮的异款茶与异款杯位都必须更换；\n"
        "- 每轮左、中、右三个杯位放异款的次数一样多；\n"
        "- 已装盘照实保留，只有空位可以再倒；\n"
        "- 每轮倒出的 A/B 杯数不超过该轮余茶。\n\n"
        "**目标**：未装盘盘面与原单杯序不同的盘数最少；并列时再让改动杯数最少。\n\n"
        "**快算**：首轮所有杯位都已装好时，首轮照常核对异款杯位分布，"
        "第二轮只按每人必须换的异款茶与实际空位分配异款杯位并核对余茶；"
        "结果与常规求解一致。\n\n"
        "杯位用 0/1/2 表示左/中/右。不可行时返回 `feasible=false` 与原因。"
    ),
    version="1.1.0",
)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _to_ctx(rv) -> ReviewerCtx:
    return ReviewerCtx(
        name=rv.name,
        original=(tuple(rv.original[0]), tuple(rv.original[1])),
        placed=(tuple(rv.placed[0]), tuple(rv.placed[1])),
    )


def _format(req: PlanRequest, result: Result) -> PlanResponse:
    if not result.feasible:
        return PlanResponse(
            feasible=False,
            message=result.message,
            kept_placed_cups=result.kept_placed,
        )

    out_reviewers: list[ReviewerPlan] = []
    for rv_in, trays in zip(req.reviewers, result.plans):
        rounds: list[RoundPlan] = []
        for rd in range(2):
            order = list(trays[rd])
            # the odd tea is the minority label (exactly one cup)
            odd_tea = next(t for t in ("A", "B") if order.count(t) == 1)
            diff = sum(
                1
                for i in range(3)
                if rv_in.placed[rd][i] is None and order[i] != rv_in.original[rd][i]
            )
            rounds.append(
                RoundPlan(
                    round=rd + 1,
                    order=order,
                    odd_tea=odd_tea,
                    odd_slot=order.index(odd_tea),
                    changed_poured_cups=diff,
                    differs_from_original=order != list(rv_in.original[rd]),
                )
            )
        out_reviewers.append(
            ReviewerPlan(
                name=rv_in.name,
                original=[list(rv_in.original[0]), list(rv_in.original[1])],
                placed=[list(rv_in.placed[0]), list(rv_in.placed[1])],
                rounds=rounds,
            )
        )

    return PlanResponse(
        feasible=True,
        reviewers=out_reviewers,
        usage=[RoundUsage(**u) for u in result.usage],
        changed_trays=result.changed_trays,
        changed_poured_cups=result.changed_cups,
        kept_placed_cups=result.kept_placed,
    )


@app.post("/plan", response_model=PlanResponse)
async def plan(req: PlanRequest) -> PlanResponse:
    ctxs = [_to_ctx(rv) for rv in req.reviewers]
    remaining = [{"A": r.A, "B": r.B} for r in req.remaining]

    # Route by whether the first round still has empty cups.  The two lanes
    # have independent single-worker queues, so a fast request never waits
    # behind a regular solve that is running or queued.
    fast = round1_is_full(ctxs)
    pool = _executor("fast" if fast else "regular")
    fn = solve_fast if fast else solve
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(pool, fn, ctxs, remaining)
    return _format(req, result)
