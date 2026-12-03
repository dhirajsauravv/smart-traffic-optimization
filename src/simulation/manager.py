"""Own TraCI connections and measure vehicle changes once per simulation second."""
from bisect import bisect_left
from collections import Counter, deque
from pathlib import Path
from uuid import uuid4
import xml.etree.ElementTree as ET

from src.utils.config import DIRECTIONS, binary
from src.simulation.demand import VEHICLES
import traci
import traci.constants as tc

FIELDS = (
    tc.VAR_ROAD_ID, tc.VAR_LANE_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED, tc.VAR_LENGTH,
    tc.VAR_TYPE, tc.VAR_WAITING_TIME, tc.VAR_ACCUMULATED_WAITING_TIME,
    tc.VAR_TIMELOSS, tc.VAR_CO2EMISSION, tc.VAR_POSITION,
)


class Simulation:
    """One connection, one-second steps and a short causal history buffer."""

    def __init__(self, cfg: Path, c: dict, scenario: str, seed: int, gui: bool = False):
        self.c = c
        self.cfg = cfg
        self.scenario = scenario
        self.seed = seed
        self.gui = gui
        self.args = [
            "-c", str(cfg), "--seed", str(seed), "--no-step-log",
            "--time-to-teleport", "-1", "--waiting-time-memory",
            str(c["seconds"] + c["horizon"] + 1), "--no-warnings", "true",
        ]
        vehicles = ET.parse(cfg.parent / "traffic.rou.xml").findall("vehicle")
        self.scheduled = {v.get("id"): int(float(v.get("depart"))) for v in vehicles}
        self.depart_times = sorted(self.scheduled.values())
        self.conn = None

    def __enter__(self):
        label = uuid4().hex
        gui_options = ["--start", "--quit-on-end"] if self.gui else []
        traci.start([binary("sumo-gui" if self.gui else "sumo"), *gui_options, *self.args],
                    label=label, doSwitch=False)
        self.conn = traci.getConnection(label)
        try:
            self.reset()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        if self.conn:
            self.conn.close()
            self.conn = None

    def reset(self, reload: bool = False) -> None:
        """Start all Python-side accumulators at the same instant as SUMO."""
        if reload:
            self.conn.load(self.args)
        self.t = self.phase = self.start = self.end = self.upcoming = 0
        self.last = [0] * 4
        self.cars = {}
        self.inserted = {}
        self.finished = {}
        self.loss = {}
        self.co2 = 0
        self.waits = Counter()
        self.history = deque(maxlen=4)
        self.window = deque(maxlen=self.c["interval"])
        self.old_ids = [set() for _ in DIRECTIONS]
        self.started, self.ended = (), ()
        self.conn.trafficlight.setProgram("J", "protected")
        self.lengths = {d: self.conn.lane.getLength(d + "in_0") for d in DIRECTIONS}
        self.conn.junction.subscribeContext("J", tc.CMD_GET_VEHICLE_VARIABLE, self.c["road_m"] * 2, FIELDS)
        self.conn.simulation.subscribe([
            tc.VAR_DEPARTED_VEHICLES_IDS, tc.VAR_ARRIVED_VEHICLES_IDS,
            tc.VAR_COLLIDING_VEHICLES_NUMBER, tc.VAR_TELEPORT_STARTING_VEHICLES_NUMBER,
        ])
        self.snapshot = self.observe()
        self.history.append(self.snapshot)

    def signal(self, phase: int, seconds: int) -> None:
        self.conn.trafficlight.setPhase("J", phase)
        # Reserve one extra second so SUMO never switches automatically at the
        # decision boundary before the Python scheduler takes its observation.
        self.conn.trafficlight.setPhaseDuration("J", seconds + 1)
        self.phase, self.start, self.end = phase, self.t, self.t + seconds

    def tick(self) -> None:
        self.conn.simulationStep()
        self.t += 1
        sim = self.conn.simulation.getSubscriptionResults()
        if sim[tc.VAR_COLLIDING_VEHICLES_NUMBER] or sim[tc.VAR_TELEPORT_STARTING_VEHICLES_NUMBER]:
            raise RuntimeError(f"Collision or teleport during measured episode at {self.meta()}")
        self.started = sim[tc.VAR_DEPARTED_VEHICLES_IDS]
        self.ended = sim[tc.VAR_ARRIVED_VEHICLES_IDS]
        self.inserted.update(dict.fromkeys(self.started, self.t - 1))
        self.finished.update(dict.fromkeys(self.ended, self.t))
        self.cars = self.conn.junction.getContextSubscriptionResults("J") or {}
        ids = [set() for _ in DIRECTIONS]
        self.halted = 0
        self.loss_step = self.co2 = 0.
        for vehicle_id, values in self.cars.items():
            edge = values[tc.VAR_ROAD_ID]
            if edge.endswith("in"):
                ids[DIRECTIONS.index(edge[0])].add(vehicle_id)
            if values[tc.VAR_SPEED] < .1:
                self.waits[vehicle_id] += 1
                self.halted += 1
            loss = values[tc.VAR_TIMELOSS]
            self.loss_step += max(0, loss - self.loss.get(vehicle_id, 0))
            self.loss[vehicle_id] = loss
            self.co2 += max(0, values[tc.VAR_CO2EMISSION])
        self.window.append([(len(now - old), len(old - now)) for now, old in zip(ids, self.old_ids)])
        self.old_ids = ids
        if self.phase % 3 == 0:
            self.last[self.phase // 3] = self.t
        self.snapshot = self.observe()
        if self.t % self.c["interval"] == 0:
            self.history.append(self.snapshot)

    def observe(self) -> dict:
        """Aggregate subscriptions without summing successive cumulative waits."""
        row = {}
        for i, direction in enumerate(DIRECTIONS):
            cars = [self.cars[k] for k in sorted(self.old_ids[i])]
            length = self.lengths[direction]
            count = len(cars)
            halted = [v for v in cars if v[tc.VAR_SPEED] < .1]
            queue_m = 0.
            for lane in range(2):
                lane_id = f"{direction}in_{lane}"
                tail_distances = (length - v[tc.VAR_LANEPOSITION] + v[tc.VAR_LENGTH]
                                  for v in halted if v[tc.VAR_LANE_ID] == lane_id)
                queue_m += max(tail_distances, default=0)
            types = Counter(v[tc.VAR_TYPE] for v in cars)
            values = dict(
                count=count, queue=len(halted), queue_m=queue_m, density=count * 1000 / (2 * length),
                occupancy=sum(v[tc.VAR_LENGTH] for v in cars) * 100 / (2 * length),
                speed=sum(v[tc.VAR_SPEED] for v in cars) / max(1, count),
                wait=sum(v[tc.VAR_WAITING_TIME] for v in cars),
                max_wait=max((v[tc.VAR_WAITING_TIME] for v in cars), default=0),
                accumulated=sum(v[tc.VAR_ACCUMULATED_WAITING_TIME] for v in cars),
                arrivals=sum(step[i][0] for step in self.window) / max(1, len(self.window)),
                departures=sum(step[i][1] for step in self.window) / max(1, len(self.window)),
                red_age=self.t - self.last[i], **{kind: types[kind] for kind in VEHICLES},
            )
            row.update({f"{direction}_{field}": value for field, value in values.items()})
        row.update(
            phase=self.phase, elapsed=self.t - self.start, total_count=len(self.cars),
            total_queue=sum(row[d + "_queue"] for d in DIRECTIONS), total_wait=sum(self.waits.values()),
            current_wait=sum(v[tc.VAR_WAITING_TIME] for v in self.cars.values()),
            departed=len(self.inserted), arrived=len(self.finished),
            throughput=len(self.finished) * 3600 / max(1, self.t),
            time_loss=sum(self.loss.values()), co2_mg_s=self.co2,
            travel_s=sum(t - self.inserted[k] for k, t in self.finished.items()) / max(1, len(self.finished)),
            pending=bisect_left(self.depart_times, self.t) - len(self.inserted),
        )
        return row

    def meta(self) -> dict:
        return dict(scenario=self.scenario, seed=self.seed, episode=f"{self.scenario}-{self.seed}", time=self.t)


class Batch:
    """Reuse one SUMO process across sequential episodes with independent reloads."""
    def __init__(self):
        self.owner = None

    def __enter__(self):
        return self

    def session(self, simulation: Simulation) -> Simulation:
        if self.owner is None:
            self.owner = simulation.__enter__()
        else:
            simulation.conn = self.owner.conn
            simulation.reset(reload=True)
        return simulation

    def __exit__(self, *exc):
        if self.owner:
            self.owner.__exit__(*exc)

