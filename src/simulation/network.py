"""Compile explicit movements and verify SUMO's junction conflict matrix."""
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from src.utils.config import DIRECTIONS, ROOT, binary


def write_xml(root: ET.Element, path: Path) -> None:
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def movements(i: int) -> list[str]:
    """Left, straight and right destinations from NESW origin i."""
    return [DIRECTIONS[(i + offset) % 4] for offset in (1, 2, 3)]


def checked_states(path: Path) -> list[str]:
    """Resolve TLS link indices independently of the junction's conflict indices."""
    net = ET.parse(path)
    junction = net.find(".//junction[@id='J']")
    if junction is None or net.getroot().get("lefthand") != "true":
        raise ValueError("Expected a left-hand network with central junction J")
    internal = junction.get("intLanes").split()
    # SUMO stores the bit for junction link zero on the right.
    foes = {int(r.get("index")): r.get("foes")[::-1] for r in junction.findall("request")}
    links = net.findall(".//connection[@tl='J']")
    if sorted(int(link.get("linkIndex")) for link in links) != list(range(12)):
        raise ValueError("Expected twelve uniquely indexed traffic-light links")

    states = []
    for i, direction in enumerate(DIRECTIONS):
        group = [link for link in links if link.get("from") == direction + "in"]
        if {link.get("to") for link in group} != {t + "out" for t in movements(i)}:
            raise ValueError(f"Unexpected movements from {direction}")

        indices = []
        for link in group:
            lane = link.get("via")
            # A protected turn may have an intermediate waiting lane. The final
            # internal lane identifies this movement in the request matrix.
            visited = set()
            while lane not in internal:
                if lane in visited or lane is None:
                    raise ValueError(f"Unresolved internal lane for {link.attrib}")
                visited.add(lane)
                edge, number = lane.rsplit("_", 1)
                step = net.find(f".//connection[@from='{edge}'][@fromLane='{number}'][@to='{link.get('to')}']")
                lane = step.get("via") if step is not None else None
            indices.append(internal.index(lane))
        if any(foes[a][b] == "1" for a in indices for b in indices):
            raise ValueError(f"Conflicting movements in protected {direction} phase")
        state = ["r"] * len(links)
        for link in group:
            state[int(link.get("linkIndex"))] = "G"
        states.append("".join(state))
    return states


def build(config: dict, folder: Path = ROOT / "simulation/network") -> Path:
    """Write plain XML, compile it with netconvert and emit a verified TLS program."""
    folder.mkdir(parents=True, exist_ok=True)
    nodes, edges, connections = (ET.Element(tag) for tag in ("nodes", "edges", "connections"))
    ET.SubElement(nodes, "node", id="J", x="0", y="0", type="traffic_light")
    directions = zip(DIRECTIONS, [(0, 1), (1, 0), (0, -1), (-1, 0)])
    for i, (direction, (x, y)) in enumerate(directions):
        ET.SubElement(nodes, "node", id=direction, x=str(x * config["road_m"]), y=str(y * config["road_m"]))
        for start, end, suffix in [(direction, "J", "in"), ("J", direction, "out")]:
            attributes = {
                "id": direction + suffix, "from": start, "to": end, "numLanes": "2",
                "speed": str(config["speed_mps"]), "width": str(config["lane_width_m"]),
            }
            ET.SubElement(edges, "edge", attributes)
        for dest, lane in zip(movements(i), [0, 0, 1]):
            ET.SubElement(connections, "connection", {
                "from": direction + "in", "to": dest + "out", "fromLane": str(lane), "toLane": str(lane)
            })
    names = ["nodes.nod.xml", "edges.edg.xml", "connections.con.xml"]
    for element, name in zip([nodes, edges, connections], names):
        write_xml(element, folder / name)
    output = folder / "traffic.net.xml"
    command = [binary("netconvert"), "--lefthand", "true", "--no-turnarounds", "true",
               "-n", names[0], "-e", names[1], "-x", names[2], "-o", output.name]
    subprocess.run(command, cwd=folder, check=True)
    states = checked_states(output)
    additional = ET.Element("additional")
    logic = ET.SubElement(additional, "tlLogic", id="J", type="static", programID="protected", offset="0")
    clearance = config["yellow"] + config["all_red"]
    fixed = min(config["max_green"], (config["max_red"] - 4 * clearance) // 3,
                max(config["min_green"], config["fixed_green"]))
    for state in states:
        intervals = [(fixed, state), (config["yellow"], state.replace("G", "y")), (config["all_red"], "r" * len(state))]
        for duration, signal in intervals:
            ET.SubElement(logic, "phase", duration=str(duration), state=signal)
    write_xml(additional, folder / "signals.add.xml")
    return output

