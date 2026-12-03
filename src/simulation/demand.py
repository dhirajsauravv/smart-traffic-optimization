"""Seeded synthetic arrivals, class mix and connected two-edge trips."""
import math
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from src.simulation.network import checked_states, movements, write_xml
from src.utils.config import DIRECTIONS, ROOT

# Length (m), maximum speed (m/s), acceleration and braking (m/s²), gap (m), tau (s).
VEHICLES = {
    "car": (4.4, 14, 2.6, 4.5, 2.1, 1),
    "motorcycle": (2.1, 15, 3.4, 5, 1, 1),
    "bus": (11, 11, 1.3, 4, 2.7, 1.3),
    "truck": (9, 10, 1.2, 3.8, 2.8, 1.4),
    "auto": (2.9, 11, 2, 4.2, 1.4, 1.1),
}


def multiplier(name: str, t: float, i: int) -> float:
    """Intensity multiplier at normalized episode time t on approach i."""
    if name == "surge":
        return 2.8 if .4 <= t < .7 else .8
    if name == "varying":
        return 1 + .65 * math.sin(2 * math.pi * t + i)
    if name in ("morning", "evening"):
        return max(0., .7 + .8 * (1 - abs(2 * t - 1)))
    return 1.


def generate(c: dict, name: str, seed: int, folder: Path, net: Path | None = None) -> Path:
    """Generate explicit departure times, vehicle classes and connected routes."""
    folder.mkdir(parents=True, exist_ok=True)
    net = net or ROOT / "simulation/network/traffic.net.xml"
    checked_states(net)
    rng = random.Random(seed)
    routes = ET.Element("routes")
    fields = ("length", "maxSpeed", "accel", "decel", "minGap", "tau")
    for kind, parameters in c.get("vehicle_parameters", VEHICLES).items():
        vehicle_class = {"car": "passenger", "auto": "passenger"}.get(kind, kind)
        ET.SubElement(routes, "vType", id=kind, vClass=vehicle_class, sigma="0.4",
                      **dict(zip(fields, map(str, parameters))))

    trips = []
    end_time = c["seconds"] + c["horizon"]
    for i, direction in enumerate(DIRECTIONS):
        rate = c["rates"][name][i]
        if rate == 0:
            continue
        peak = {"surge": 2.8, "varying": 1.65, "morning": 1.5, "evening": 1.5}.get(name, 1)
        period = 3600 / (rate * peak)
        t = 0
        while t < end_time:
            t += rng.expovariate(1 / period) if c["arrival"] == "poisson" else period
            if t >= end_time or rng.random() * peak > multiplier(name, t / c["seconds"], i):
                continue
            destination = rng.choices(movements(i), c["turns"][i])[0]
            kind = rng.choices(list(c["mix"]), list(c["mix"].values()))[0]
            trips.append((int(t), direction, destination, kind))

    for number, (t, direction, destination, kind) in enumerate(sorted(trips)):
        vehicle = ET.SubElement(routes, "vehicle", id=f"{direction}{number}", depart=str(t),
                                type=kind, departLane="best")
        ET.SubElement(vehicle, "route", edges=f"{direction}in {destination}out")
    route_file = folder / "traffic.rou.xml"
    write_xml(routes, route_file)
    setup = ET.Element("configuration")
    inputs = ET.SubElement(setup, "input")
    for tag, path in [("net-file", net), ("additional-files", net.parent / "signals.add.xml"),
                      ("route-files", route_file)]:
        ET.SubElement(inputs, tag, value=Path(os.path.relpath(path, folder)).as_posix())
    ET.SubElement(ET.SubElement(setup, "time"), "end", value=str(c["seconds"]))
    write_xml(setup, folder / "traffic.sumocfg")
    return folder / "traffic.sumocfg"


