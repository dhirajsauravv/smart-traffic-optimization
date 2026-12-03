"""Analyze generated traffic demand."""
import xml.etree.ElementTree as ET
from src.utils.config import ROOT, DIRECTIONS
from src.simulation.demand import VEHICLES

def scheduled_volumes(c: dict, episodes) -> list[dict]:
    """Count unique scheduled trips by approach/class within the episode window."""
    from collections import Counter

    counts = Counter()
    for scenario, seed in episodes:
        source = ROOT / "simulation/scenarios" / c["profile"] / f"{scenario}-{seed}" / "traffic.rou.xml"
        for vehicle in ET.parse(source).findall("vehicle"):
            if float(vehicle.get("depart")) < c["seconds"]:
                origin = vehicle.find("route").get("edges").split()[0][0]
                counts[origin, vehicle.get("type")] += 1
    return [dict(direction=d, vehicle_type=kind, trips=counts[d, kind])
            for d in DIRECTIONS for kind in VEHICLES]
