"""Headless live worker. The worker owns its network, routes, TraCI and lease."""
import csv
import json
import sys
import time
import traceback
from pathlib import Path
from dashboard.components.ipc import publish,read
from src.simulation.network import build
from src.simulation.demand import generate
from src.simulation.manager import Simulation,tc
from src.controllers.signal import advance
from src.models.train import load_model
from src.data_collection.episodes import save

def run(folder: Path):
    spec = read(folder/"job.json")
    c = spec["settings"]
    net = build(c,folder/"network")
    cfg = generate(c,spec["scenario"],spec["seed"],folder,net)
    model = load_model(c,spec["controller"],fallback=True)
    events = []
    with Simulation(cfg,c,spec["scenario"],spec["seed"]) as sim, (folder/"replay.csv").open("w",newline="") as f:
        writer = None
        while sim.t<c["seconds"]:
            ctl = read(folder/"control.json")
            if ctl["mode"]=="stop" or time.time()-ctl["heartbeat"]>45:
                break
            if ctl["mode"]=="pause":
                time.sleep(.15)
                continue
            event = advance(sim,spec["controller"],model)
            if event:
                events.append(event)
            sim.tick()
            frame = {**sim.meta(),**sim.snapshot,"remaining":sim.end-sim.t,
                "positions":[v[tc.VAR_POSITION] for v in sim.cars.values()]}
            publish(folder/"frame.json",frame)
            if sim.t%c["interval"]==0:
                row = dict(frame, positions=json.dumps(frame["positions"]))
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=row); writer.writeheader()
                writer.writerow(row)
                f.flush()
            time.sleep(1/max(1,ctl["speed"]))
    save(folder/"decisions.csv",events)
    publish(folder/"status.json",{"message":"Finished","ok":True})

if __name__=="__main__":
    folder = Path(sys.argv[1])
    try:
        run(folder)
    except Exception:
        publish(folder/"status.json",{"message":traceback.format_exc(),"ok":False})
        raise

