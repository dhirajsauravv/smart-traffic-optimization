"""Project paths, SUMO installation discovery and settings."""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import site
if (ROOT / ".deps").is_dir():
    site.addsitedir(str(ROOT / ".deps"))

DIRECTIONS = "NESW"
HOME = Path(os.environ.get("SUMO_HOME", Path(shutil.which("sumo") or "bin/sumo").resolve().parents[1]))
if (HOME / "tools").is_dir():
    sys.path.insert(0, str(HOME / "tools"))

def binary(name: str) -> str:
    path = shutil.which(name, path=str(HOME / "bin")) or shutil.which(name)
    if not path:
        raise RuntimeError(f"Install SUMO and set SUMO_HOME to locate {name}")
    return path

def settings(profile="smoke", path=None) -> dict:
    config = json.loads(Path(path or ROOT / "configs/default.json").read_text(encoding="utf-8-sig"))
    config.update(config["profiles"][profile])
    config["profile"] = profile
    validate(config)
    return config

def validate(c: dict):
    """Reject unsafe timings or invalid experiment parameters before launching SUMO."""
    import math
    positive = ["road_m","speed_mps","lane_width_m","interval","horizon","seconds","min_green","max_green","yellow","all_red","every","limit"]
    if any(not math.isfinite(c[k]) or c[k]<=0 for k in positive):
        raise ValueError("Lengths, rates of sampling and durations must be positive")
    if any(type(c[k]) is not int for k in ["interval","horizon","seconds","min_green","max_green","yellow","all_red","every","limit"]):
        raise ValueError("Durations and sampling counts use whole seconds")
    if c["min_green"]>c["max_green"] or not 0<=c["warmup"]<c["seconds"]:
        raise ValueError("Invalid green bounds or warm-up window")
    if c["max_red"]<3*c["min_green"]+4*(c["yellow"]+c["all_red"]):
        raise ValueError("Red limit cannot accommodate one minimum service cycle")
    if any(type(g) is not int or g<=0 for g in c["candidates"]) or not c["candidates"]:
        raise ValueError("Supply positive integer candidate durations")
    if c["arrival"] not in ("poisson","periodic"):
        raise ValueError("Unknown arrival distribution")
    if set(c["mix"])!={"car","bus","truck","motorcycle","auto"} or len(c["turns"])!=4:
        raise ValueError("Expected five vehicle types and four approach turn distributions")
    if set(c["weights"])!={"queue","waiting","deficit","fairness"} or abs(sum(c["weights"].values())-1)>1e-6:
        raise ValueError("Objective weights must sum to one")
    if any(len(row)!=3 for row in c["turns"]) or any(len(row)!=4 for row in c["rates"].values()):
        raise ValueError("Expected three turn weights and four approach rates")
    for row in [c["mix"].values(),c["weights"].values(),*c["turns"]]:
        if any(not math.isfinite(v) or v<0 for v in row) or sum(row)<=0:
            raise ValueError("Distributions must have nonnegative finite weights and positive total")
    if any(not math.isfinite(v) or v<0 for row in c["rates"].values() for v in row):
        raise ValueError("Hourly arrival rates must be finite and nonnegative")
    if any(v<=0 for v in c["scales"].values()):
        raise ValueError("Normalization scales must be positive")
    if not math.isfinite(c.get("terminal_weight", .1)) or c.get("terminal_weight", .1)<0:
        raise ValueError("Terminal backlog weight must be nonnegative and finite")
    if "vehicle_parameters" in c:
        params = c["vehicle_parameters"]
        if set(params)!=set(c["mix"]) or any(len(row)!=6 or any(not math.isfinite(v) or v<=0 for v in row) for row in params.values()):
            raise ValueError("Supply six positive physical parameters per vehicle class")
    if len(set(c["seeds"]))!=len(c["seeds"]) or len(c["seeds"])<4:
        raise ValueError("Supply at least four unique label seeds")
    if set(c["seeds"]).intersection(c.get("evaluation_seeds", [701,702])):
        raise ValueError("Reserve independent seeds for closed-loop evaluation")
