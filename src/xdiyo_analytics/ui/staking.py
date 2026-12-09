"""Registration and versioned recipe contract for offline archive replays."""

from copy import deepcopy
from inspect import signature

from ..evaluation.staking import UnitImpact, DiscreteLadder, CubicLadder
from ..evaluation.staking_stream import SideSelection
from ..evaluation.staking_review import ScaleReview, ScaleStressGrid
from ..evaluation.staking_recipe import InitialScale, StakingReplay, StakingVariant
from ..evaluation.stake_policy import (
    FixedStake,
    FixedFraction,
    FractionalKelly,
    ModelProbabilitySource,
    RiskLimits,
)

COMPONENTS = (
    UnitImpact,
    DiscreteLadder,
    CubicLadder,
    SideSelection,
    ScaleReview,
    ScaleStressGrid,
    InitialScale,
    StakingReplay,
    StakingVariant,
)
POLICIES = (FixedStake, FixedFraction, FractionalKelly, UnitImpact, DiscreteLadder, CubicLadder)


def key(cls):
    return "evaluation." + cls.__name__


def register_staking(catalog):
    for cls in COMPONENTS:
        catalog.register(key(cls), cls, category="allocation" if cls in POLICIES else "staking_replay")


def validate_staking_recipe(recipe):
    if (
        set(recipe) != {"kind", "version", "name", "replay"}
        or recipe["version"] != 1
        or not isinstance(recipe["name"], str)
        or not recipe["name"].strip()
    ):
        raise ValueError("A named version 1 staking replay recipe is required.")

    def literal(value):
        if isinstance(value, list):
            return all(literal(item) for item in value)
        return value is None or isinstance(value, (str, int, float, bool))

    def check(node, allowed):
        if not isinstance(node, dict) or set(node) - {"component", "params"}:
            raise ValueError("Malformed staking component.")
        cls = next((c for c in allowed if node.get("component") == key(c)), None)
        if cls is None:
            raise ValueError(f"Unexpected staking component: {node.get('component')}")
        params = node.get("params", {})
        signature(cls).bind(**params)
        nested = {
            "selection": (SideSelection,),
            "policy": POLICIES,
            "review": (ScaleReview,),
            "initial_scale": (InitialScale,),
            "calibration": (ScaleReview,),
            "stress_grid": (ScaleStressGrid,),
            "risk_limits": (RiskLimits,),
            "probability_source": (ModelProbabilitySource,),
        }
        for name, value in params.items():
            if name == "variants":
                if not isinstance(value, dict) or not value:
                    raise ValueError("At least one named staking variant is required.")
                for variant in value.values():
                    check(variant, (StakingVariant,))
            elif name in nested and value is not None:
                check(value, nested[name])
            elif not literal(value):
                raise ValueError(f"Unexpected object in staking parameter {name}.")

    check(recipe["replay"], (StakingReplay,))
    return deepcopy(recipe)


def decorate(components):
    def child(*classes):
        ids = [key(cls) for cls in classes]
        return dict(kind="component", components=ids, initial_component=ids[0])

    widgets = {
        "policy": child(*POLICIES),
        "review": child(ScaleReview),
        "calibration": child(ScaleReview),
        "stress_grid": child(ScaleStressGrid),
        "selection": child(SideSelection),
        "initial_scale": child(InitialScale),
        "risk_limits": child(RiskLimits),
        "variants": dict(kind="map", item=child(StakingVariant)),
        "amount_basis": dict(kind="select", choices=["realized_wealth", "initial_capital"]),
        "method": dict(
            kind="select",
            choices=["reference_price", "selected_odds", "odds_only_proxy", "selected_outcomes"],
        ),
        "window": dict(kind="select", choices=["expanding", "last_window"]),
        "replay_setting": dict(
            kind="select",
            choices=[
                "native",
                "archive_discrete_funded",
                "archive_discrete_unconstrained",
                "archive_cubic_funded",
            ],
        ),
        "candidates": dict(kind="list", item=dict(kind="number", min=0, max=1)),
        "boundaries": dict(kind="list", item=dict(kind="text")),
        "draw_veto": dict(kind="optional_number", null_label="No draw veto"),
        "cap": dict(kind="optional_number", null_label="Uncapped"),
    }
    numeric = {
        "b",
        "max_exposure_fraction",
        "max_drawdown",
        "interval_months",
        "initial_capital",
        "settled_profit",
        "peak_settled_profit",
        "per_ticket_fraction",
        "reserve_fraction",
    }
    for cls in (*COMPONENTS, RiskLimits):
        for f in components[key(cls)]["fields"]:
            name = f["name"]
            if name in widgets:
                f.update(widgets[name])
            if name in numeric:
                f.update(kind="number")
            f.update(primary=True)
    review = {f["name"]: f for f in components[key(ScaleReview)]["fields"]}
    review["stress_grid"].update(
        title="Loss stress grid",
        help="Optional for compounded unit impact. Replaces the manual grid while enabled; "
             "the monthly review still scores candidates the same way.",
    )
    review["candidates"].update(visible_when={"stress_grid": [None]})
    stress = components[key(ScaleStressGrid)]
    stress.update(title="Loss stress grid", description=(
        "Build candidate stakes from a minimum useful stake and a sequential losing streak. "
        "This is a sizing scenario, not a drawdown or open-exposure cap."
    ))
    grid = {f["name"]: f for f in stress["fields"]}
    grid["min_stake_fraction"].update(kind="number", min=0, max=1, initial=0.002,
        title="Minimum stake fraction of bankroll",
        help="At the reference odds. Enter 0.002 for 0.2%.")
    grid["min_remaining_fraction"].update(kind="number", min=0, max=1, initial=0.90,
        title="Minimum bankroll fraction remaining",
        help="After the reference loss streak. Enter 0.90 to tolerate a 10% loss in this scenario.")
    grid["reference_odds"].update(kind="number", primary=False, title="Reference decimal odds",
        help="Decimal odds above one, used for both the floor and the loss stress test.")
    grid["loss_streak"].update(kind="number", step=1, min=1, primary=False,
        title="Consecutive losses", help="Each loss settles before the next stake is sized.")
    grid["points"].update(kind="number", step=1, min=2, max=51, primary=False,
        title="Grid points", help="Evenly spaced across the range, including both bounds. "
        "The starting b is also a candidate if not already on the grid.")
    context = components["evaluation.StakeContext"]["fields"]
    for f in context:
        if f["name"] in numeric:
            f.update(kind="number")
