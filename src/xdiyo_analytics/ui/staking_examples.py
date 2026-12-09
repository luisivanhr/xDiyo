"""Runnable recipes sharing small, explicitly illustrative inputs."""

from .recipe import node


def examples():
    def component(name, **params):
        return node("evaluation." + name, **params)

    base = "example:"
    fixed = component("UnitImpact", b=0.008)
    ladder = "DiscreteLadder"
    grid = [0.004, 0.008, 0.016]
    annual = component("ScaleReview", candidates=grid, boundaries=["2024-07-01", "2025-07-01"])
    periodic = component("ScaleReview", candidates=grid, first_review="2024-07-01", interval_months=1)

    def variant(policy, **kw):
        return component("StakingVariant", policy=policy, **kw)

    variants = {
        "Flat 1u": variant(component("FixedStake", amount=1, currency="u")),
        "Unit impact fixed initial capital": variant(
            component("UnitImpact", b=0.008, amount_basis="initial_capital")
        ),
        "Unit impact compounded": variant(fixed),
        "Calibrated once": variant(
            fixed,
            initial_scale=component(
                "InitialScale", method="selected_odds", forecasts_path=base + "earlier.csv"
            ),
        ),
        "Outcome calibration once": variant(
            fixed,
            initial_scale=component(
                "InitialScale",
                method="selected_outcomes",
                forecasts_path=base + "earlier.csv",
                outcomes_path=base + "earlier-results.csv",
                calibration=annual,
            ),
        ),
        "Annual review": variant(fixed, review=annual),
        "Monthly review": variant(fixed, review=periodic),
        "Monthly stress grid": variant(
            fixed,
            review=component(
                "ScaleReview", first_review="2024-07-01", interval_months=1,
                stress_grid=component(
                    "ScaleStressGrid", min_stake_fraction=0.002, min_remaining_fraction=0.90
                ),
            ),
        ),
        "Capped cubic stepback": variant(component("CubicLadder", cap=64, stepback=True, width=0.1)),
        "Cubic archive clock": variant(
            component("CubicLadder", cap=64, stepback=True, width=0.1),
            replay_setting="archive_cubic_funded",
        ),
        "Cubic with equity caps": variant(
            component("CubicLadder"),
            risk_limits=component("RiskLimits", per_ticket_fraction=0.02, reserve_fraction=0.15),
        ),
    }
    for cap in (64, None):
        for stepback in (True, False):
            name = ("64u" if cap else "Uncapped") + " " + ("stepback" if stepback else "sticky")
            policy = component(ladder, cap=cap, stepback=stepback)
            variants[name] = variant(policy)
            for setting in ("funded", "unconstrained"):
                variants[name + " archive " + setting] = variant(
                    policy, replay_setting="archive_discrete_" + setting
                )

    def recipe(name, policies):
        return dict(
            kind="staking_replay",
            version=1,
            name=name,
            replay=component(
                "StakingReplay",
                forecasts_path=base + "forecasts.csv",
                outcomes_path=base + "outcomes.csv",
                variants=policies,
                selection=component("SideSelection", draw_veto=0.24),
            ),
        )

    combined = list(variants)[:7]
    return {
        **{k: recipe(k, {k: v}) for k, v in variants.items()},
        "Matched sizing comparison": recipe(
            "Matched sizing comparison", {k: variants[k] for k in combined}
        ),
    }
