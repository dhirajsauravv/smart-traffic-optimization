"""Duration policies and the single scheduler allowed to change signal phases."""
import logging
import math
from typing import Callable

from src.features.state import encode
from src.utils.config import DIRECTIONS


def feasible(sim) -> list[int]:
    """Reserve enough time for all later reds to receive minimum service on time."""
    c = sim.c
    clearance = c["yellow"] + c["all_red"]
    upper = c["max_green"]
    for step in range(1, 4):
        age = sim.t - sim.last[(sim.upcoming + step) % 4]
        clearance_needed = step * clearance + (step - 1) * c["min_green"]
        upper = min(upper, c["max_red"] - age - clearance_needed)
    upper = max(upper, c["min_green"])
    return sorted({c["min_green"], *(g for g in c["candidates"] if c["min_green"] <= g <= upper)})


def rule(sim) -> float:
    """Estimate required service time from the approaching platoon and its queue."""
    d = DIRECTIONS[sim.upcoming]
    r, c = sim.snapshot, sim.c
    if not r[d + "_count"]:
        return c["min_green"]
    requested = (
        c["min_green"]
        + 1.65 * r[d + "_queue"]
        + .28 * r[d + "_density"]
        + min(10, r[d + "_max_wait"] / 12)
        + min(6, 12 * r[d + "_arrivals"])
    )
    return min(c["max_green"], requested)


# Each controller takes the current simulation, feasible choices and optional
# serialized pipeline. It returns requested seconds and any estimated costs.
Policy = Callable[..., tuple[float, dict[int, float]]]


def fixed_time(sim, choices, model):
    return sim.c["fixed_green"], {}


def rule_based(sim, choices, model):
    return rule(sim), {}


def random_forest(sim, choices, model):
    import pandas as pd

    state = pd.DataFrame([encode(sim)])
    return float(model.predict(state)[0]), {}


def predictive_cost(sim, choices, model):
    import pandas as pd

    state = encode(sim)
    candidates = pd.DataFrame([dict(state, candidate=g) for g in choices])
    values = model.predict(candidates)
    if len(values) != len(choices) or not all(math.isfinite(float(v)) for v in values):
        raise ValueError("Cost prediction must be finite for every feasible action")
    costs = dict(zip(choices, map(float, values)))
    return min(costs, key=costs.get), costs


POLICIES: dict[str, Policy] = {
    "fixed": fixed_time,
    "rule": rule_based,
    "rf": random_forest,
    "xgb": predictive_cost,
}


def advance(sim, policy="rule", model=None, action=None) -> dict | None:
    """Advance only at a valid boundary and return a log entry for each green."""
    if sim.t != sim.end:
        return None
    c = sim.c
    if sim.t and sim.phase % 3 != 2:
        clearance = c["yellow"] if sim.phase % 3 == 0 else c["all_red"]
        sim.signal(sim.phase + 1, clearance)
        return None

    sim.upcoming = (sim.phase // 3 + 1) % 4 if sim.t else 0
    choices = feasible(sim)
    reason = ""
    costs = {}
    if action is None:
        controller = POLICIES[policy]
        try:
            requested, costs = controller(sim, choices, model)
            if not math.isfinite(requested):
                raise ValueError("Nonfinite requested duration")
        except Exception as error:
            if policy not in ("rf", "xgb"):
                raise
            logging.warning("Inference fallback: %s", error)
            requested, reason = rule(sim), "rule fallback"
    else:
        requested = action

    chosen = min(choices, key=lambda g: abs(g - requested))
    sim.signal(sim.upcoming * 3, chosen)
    return dict(
        **sim.meta(), approach=DIRECTIONS[sim.upcoming], policy=policy,
        requested=requested, green=chosen, costs=str(costs),
        override=reason or ("feasible rounding" if requested != chosen else ""),
    )


def decision(sim) -> bool:
    return sim.t == sim.end and (sim.t == 0 or sim.phase % 3 == 2)

