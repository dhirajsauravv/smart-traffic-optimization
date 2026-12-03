"""Episode sampling, deterministic branching and supervised target generation."""
import csv
import hashlib
import json
import os
import tempfile
from contextlib import nullcontext
from pathlib import Path

from src.controllers.signal import advance, decision, feasible
from src.features.state import encode
from src.simulation.demand import generate
from src.simulation.manager import Batch, Simulation
from src.utils.config import DIRECTIONS, ROOT


def save(path: Path, rows: list[dict]) -> None:
    """Publish a complete CSV so a dashboard cannot read a partly written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def location(c: dict, group: str) -> Path:
    return ROOT / "data" / group / c["profile"]


def demand(c: dict, scenario: str, seed: int) -> Path:
    folder = ROOT / "simulation/scenarios" / c["profile"] / f"{scenario}-{seed}"
    return generate(c, scenario, seed, folder)


def fingerprint(sim: Simulation) -> bytes:
    """Hash measured state and controller history before intervention."""
    cars = [(vehicle, sim.cars[vehicle]) for vehicle in sorted(sim.cars)]
    values = [sim.meta(), cars, sim.snapshot, list(sim.history), sim.last,
              sim.inserted, sim.finished, sim.loss]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).digest()


def restore(sim: Simulation, past: dict, t: int, expected: bytes) -> None:
    """Restart from seed, replay every previous decision and check equivalence."""
    sim.reset(reload=True)
    while sim.t < t:
        advance(sim, action=past.get(sim.t))
        sim.tick()
    sim.upcoming = (sim.phase // 3 + 1) % 4 if t else 0
    if fingerprint(sim) != expected:
        raise RuntimeError(f"Deterministic replay diverged at {sim.meta()}")


def cost(c: dict, waiting: float, queue: float, deficit: float,
         fairness: float, terminal: int) -> float:
    """Dimensionless weighted objective on a common horizon."""
    horizon = c["horizon"]
    scales = c["scales"]
    terms = {
        "waiting": waiting / (horizon * scales["waiting"]),
        "queue": queue / (horizon * scales["queue"]),
        "deficit": deficit,
        "fairness": fairness / scales["fairness"],
    }
    weighted = sum(c["weights"][key] * value for key, value in terms.items())
    return weighted + c.get("terminal_weight", .1) * terminal / scales["queue"]


def rollout(sim: Simulation, green: int) -> dict:
    """Apply one candidate, continue with the shared rule and measure outcomes."""
    start_time = sim.t
    start_done = len(sim.finished)
    wait = queue = maximum = 0
    for _ in range(sim.c["horizon"]):
        advance(sim, action=green if sim.t == start_time else None)
        sim.tick()
        row = sim.snapshot
        wait += sim.halted + row["pending"]
        queue += row["total_queue"]
        maximum = max(maximum, *(row[d + "_max_wait"] for d in DIRECTIONS))
    completed = len(sim.finished) - start_done
    unfinished = len(sim.cars) + sim.snapshot["pending"]
    deficit = unfinished / max(1, unfinished + completed)
    return dict(candidate=green, wait_vehicle_s=wait, queue_vehicle_s=queue, completed=completed,
                deficit=deficit, max_wait_s=maximum, terminal=unfinished,
                cost=cost(sim.c, wait, queue, deficit, maximum, unfinished))


def label_decision(sim: Simulation, past: dict, repeat: bool) -> tuple[dict, list[dict]]:
    """Create both datasets' rows and leave the simulation at the original state."""
    t = sim.t
    expected = fingerprint(sim)
    state = {**sim.meta(), **encode(sim)}
    outcomes = []
    for green in feasible(sim):
        outcomes.append(rollout(sim, green))
        restore(sim, past, t, expected)
    if repeat:
        first = outcomes[0]
        if rollout(sim, first["candidate"]) != first:
            raise RuntimeError(f"Repeated action produced a different outcome at {state['episode']}, t={t}")
        restore(sim, past, t, expected)
    best = min(outcomes, key=lambda row: (row["cost"], row["candidate"]))
    return dict(state, best_green=best["candidate"]), [{**state, **outcome} for outcome in outcomes]


def record(c: dict, scenario: str, seed: int, labels: bool = False, batch: Batch | None = None):
    """Sample one rule-controlled episode, optionally running counterfactual branches."""
    cfg = demand(c, scenario, seed)
    raw, states, actions, signals = [], [], [], []
    past = {}
    index = 0
    simulation = Simulation(cfg, c, scenario, seed)
    with (nullcontext(batch.session(simulation)) if batch else simulation) as sim:
        while sim.t < c["seconds"]:
            if decision(sim):
                sim.upcoming = (sim.phase // 3 + 1) % 4 if sim.t else 0
                sampled = sim.t >= c["warmup"] and index % c["every"] == 0 and len(states) < c["limit"]
                if labels and sampled:
                    state, candidates = label_decision(sim, past, repeat=not states)
                    states.append(state)
                    actions.extend(candidates)
                index += 1
            event = advance(sim)
            if event:
                signals.append(event)
                past[sim.t] = event["green"]
            sim.tick()
            if sim.t % c["interval"] == 0:
                raw.append({**sim.meta(), **sim.snapshot})
    return raw, states, actions, signals


def collect(c: dict, labels: bool = False) -> None:
    combined = [[], [], [], []]
    with Batch() as batch:
        for scenario in c["scenarios"]:
            seeds = c["seeds"][-1:] if scenario in c["unseen"] else c["seeds"]
            for seed in seeds:
                print("Collecting", scenario, seed, flush=True)
                for dest, rows in zip(combined, record(c, scenario, seed, labels, batch)):
                    dest.extend(rows)
    raw, states, actions, signals = combined
    save(location(c, "raw") / "observations.csv", raw)
    save(location(c, "raw") / "signals.csv", signals)
    if labels:
        save(location(c, "processed") / "states.csv", states)
        save(location(c, "processed") / "actions.csv", actions)

