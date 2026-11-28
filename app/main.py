"""FastAPI application: POST /plan returns the redispatch sheet."""
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from .models import (
    PlanRequest,
    PlanResponse,
    ReviewerPlan,
    RoundPlan,
    RoundUsage,
)
from .solver import ReviewerCtx, solve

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
        "杯位用 0/1/2 表示左/中/右。不可行时返回 `feasible=false` 与原因。"
    ),
    version="1.0.0",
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


@app.post("/plan", response_model=PlanResponse)
def plan(req: PlanRequest) -> PlanResponse:
    result = solve(
        [_to_ctx(rv) for rv in req.reviewers],
        [{"A": r.A, "B": r.B} for r in req.remaining],
    )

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
