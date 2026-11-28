"""Pydantic models for the tasting redispatch service.

A "tray" (盘) is one reviewer's three cups for one round.  In ``placed``,
``null`` marks a cup position that is not on the tray yet and may still be
poured from the remaining tea; a tea label means the cup is physically there
and must be kept exactly where it is.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

Tea = Literal["A", "B"]


def _valid_split(order: list[Tea]) -> bool:
    return sorted(order) in (["A", "A", "B"], ["A", "B", "B"])


class ReviewerIn(BaseModel):
    name: str = Field(..., min_length=1, description="评审标识，名单内唯一")

    original: list[list[Tea]] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="两轮原单，每轮从左到右三杯；每轮必须两杯同款、一杯异款",
    )
    placed: list[list[Optional[Tea]]] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="两轮已装盘的实际杯序；null 表示该杯位尚未装盘",
    )

    @model_validator(mode="after")
    def _check_shape(self) -> "ReviewerIn":
        for rd in range(2):
            if len(self.original[rd]) != 3:
                raise ValueError(f"{self.name} 第 {rd + 1} 轮原单必须恰好三杯")
            if not _valid_split(self.original[rd]):
                raise ValueError(
                    f"{self.name} 第 {rd + 1} 轮原单必须两杯同款、一杯异款"
                )
            if len(self.placed[rd]) != 3:
                raise ValueError(f"{self.name} 第 {rd + 1} 轮已装盘必须恰好给出三个杯位")
        return self


class RemainingIn(BaseModel):
    """Cups of each tea still pourable in one round."""

    A: int = Field(..., ge=0, description="A 款茶本轮还能倒几杯")
    B: int = Field(..., ge=0, description="B 款茶本轮还能倒几杯")


class PlanRequest(BaseModel):
    remaining: list[RemainingIn] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="[第 1 轮, 第 2 轮] 各款余茶可倒杯数",
    )
    reviewers: list[ReviewerIn] = Field(..., description="6、9 或 12 名评审")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "summary": "6 人、部分已装盘、余茶刚好够（可排）",
                    "value": {
                        "remaining": [{"A": 7, "B": 8}, {"A": 10, "B": 9}],
                        "reviewers": [
                            {
                                "name": f"评审{i + 1}",
                                "original": [
                                    ["A", "A", "B"],
                                    ["B", "A", "B"],
                                ],
                                "placed": p,
                            }
                            for i, p in enumerate(
                                [
                                    [["A", "A", "B"], ["B", "A", "B"]],
                                    [[None, None, None], [None, None, None]],
                                    [[None, None, None], [None, None, None]],
                                    [[None, None, None], [None, None, None]],
                                    [[None, None, None], [None, None, None]],
                                    [[None, None, None], [None, None, None]],
                                ]
                            )
                        ],
                    },
                },
                {
                    "summary": "缺杯：余茶不够倒满空位（无解）",
                    "value": {
                        "remaining": [{"A": 6, "B": 6}, {"A": 99, "B": 99}],
                        "reviewers": [
                            {
                                "name": f"评审{i + 1}",
                                "original": [
                                    ["A", "A", "B"],
                                    ["B", "A", "B"],
                                ],
                                "placed": [[None, None, None], [None, None, None]],
                            }
                            for i in range(6)
                        ],
                    },
                },
                {
                    "summary": "快算：首轮已全部倒好，只排第二轮（可排）",
                    "value": {
                        "remaining": [{"A": 0, "B": 0}, {"A": 5, "B": 6}],
                        "reviewers": [
                            {
                                "name": f"评审{i + 1}",
                                "original": [list(orig[0]), list(orig[1])],
                                "placed": [list(orig[0]), list(placed2)],
                            }
                            for i, (orig, placed2) in enumerate(
                                [
                                    (
                                        (("A", "A", "B"), ("A", "B", "B")),
                                        (None, None, None),
                                    ),
                                    (
                                        (("A", "B", "A"), ("A", "B", "B")),
                                        (None, "B", None),
                                    ),
                                    (
                                        (("B", "A", "B"), ("B", "A", "A")),
                                        (None, "A", "A"),
                                    ),
                                    (
                                        (("B", "B", "A"), ("A", "B", "A")),
                                        ("A", None, "A"),
                                    ),
                                    (
                                        (("B", "A", "A"), ("B", "B", "A")),
                                        ("B", "B", None),
                                    ),
                                    (
                                        (("A", "B", "B"), ("A", "A", "B")),
                                        (None, None, None),
                                    ),
                                ]
                            )
                        ],
                    },
                },
            ]
        }
    }

    @model_validator(mode="after")
    def _check_roster(self) -> "PlanRequest":
        if len(self.reviewers) not in (6, 9, 12):
            raise ValueError("评审人数必须为 6、9 或 12")
        names = [r.name for r in self.reviewers]
        if len(set(names)) != len(names):
            raise ValueError("评审姓名不能重复")
        return self


class RoundPlan(BaseModel):
    round: int
    order: list[Tea]
    odd_tea: Tea
    odd_slot: Literal[0, 1, 2]
    changed_poured_cups: int = Field(
        ..., description="本轮未装盘杯位中，新茶样与原单不同的杯数"
    )
    differs_from_original: bool = Field(
        ..., description="整盘杯序是否与原单不同（含已装盘杯）"
    )


class ReviewerPlan(BaseModel):
    name: str
    original: list[list[Tea]]
    placed: list[list[Optional[Tea]]]
    rounds: list[RoundPlan]


class RoundUsage(BaseModel):
    round: int
    poured_A: int
    poured_B: int
    remaining_A: int
    remaining_B: int


class PlanResponse(BaseModel):
    feasible: bool
    message: Optional[str] = Field(None, description="不可行时的原因")
    reviewers: list[ReviewerPlan] = Field(default_factory=list)
    usage: list[RoundUsage] = Field(default_factory=list)
    changed_trays: int = Field(
        0, description="未装盘盘面中，杯序与原单不同的盘数（优化目标）"
    )
    changed_poured_cups: int = Field(0, description="新倒的杯中与原单不同的杯数")
    kept_placed_cups: int = Field(0, description="照实保留的已装盘杯数")
