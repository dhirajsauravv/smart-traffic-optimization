"""Paired, fixed-window closed-loop controller experiments."""
from collections import Counter
from contextlib import nullcontext
import numpy as np
import pandas as pd
from src.data_collection.episodes import location,save,demand
from src.controllers.signal import advance
from src.models.train import load_model
from src.simulation.manager import Batch,Simulation,DIRECTIONS,tc

def episode(c,scenario,seed,cfg,policy,model,gui=False,callback=None,session=None):
    waits = Counter()
    queues,travel,delays,records = [],[],[],[]
    co2 = loss = max_wait = 0
    arrivals = 0
    with (nullcontext(session) if session is not None else Simulation(cfg,c,scenario,seed,gui)) as sim:
        while sim.t<c["seconds"]:
            event = advance(sim,policy,model)
            if event:
                records.append(event)
            sim.tick()
            if callback and not callback(sim):
                break
            if sim.t<=c["warmup"]:
                continue
            queues.append(sim.snapshot["total_queue"])
            arrivals += len(sim.ended)
            travel.extend(sim.t-sim.inserted[k] for k in sim.ended)
            delays.extend(sim.inserted[k]-sim.scheduled[k] for k in sim.started)
            for k,v in sim.cars.items():
                waits[k] += int(v[tc.VAR_SPEED]<.1)
            for k in sim.ended:
                waits[k] += 0
            co2 += sim.co2
            loss += sim.loss_step
            max_wait = max(max_wait,*(sim.snapshot[d+"_max_wait"] for d in DIRECTIONS))
        due = {k for k,t in sim.scheduled.items() if t<sim.t}
        pending = due-sim.inserted.keys()
        for k in pending:
            waits[k] += 0
        n = len(waits)
        return dict(scenario=scenario,seed=seed,controller=policy,avg_wait=sum(waits.values())/max(n,1),
            total_wait=sum(waits.values()),avg_queue=np.mean(queues) if queues else 0,max_queue=max(queues,default=0),
            avg_travel=np.mean(travel) if travel else None,avg_time_loss=loss/max(n,1),total_time_loss=loss,
            throughput=arrivals*3600/max(1,len(queues)),completed=arrivals,unfinished=len(due)-len(sim.finished),
            pending=len(pending),pending_delay_s=sum(sim.t-sim.scheduled[k] for k in pending),
            avg_insertion_delay=np.mean(delays) if delays else None,max_wait=max_wait,
            p95_wait=np.percentile(list(waits.values()),95) if n else 0,co2_g=co2/1000),records

def evaluate(c):
    dest = location(c,"results")
    rows,events = [],[]
    models = {p:load_model(c,p) for p in ("fixed","rule","rf","xgb")}
    # One SUMO process, isolated reloads of each immutable route file and its seed.
    with Batch() as batch:
        for scenario in c.get("evaluation_scenarios", list(c["rates"])):
            for seed in c.get("evaluation_seeds",[701,702]):
                cfg = demand(c,scenario,seed)
                for p,model in models.items():
                    print("Evaluating",scenario,seed,p,flush=True)
                    sim = batch.session(Simulation(cfg,c,scenario,seed))
                    row,signals = episode(c,scenario,seed,cfg,p,model,session=sim)
                    rows.append(row)
                    events.extend(signals)
    save(dest/"evaluation.csv",rows)
    save(dest/"decisions.csv",events)
    df = pd.DataFrame(rows)
    metrics = df.columns.drop(["scenario","seed","controller"])
    df.groupby(["scenario","controller"])[metrics].agg(["mean","std"]).to_csv(dest/"summary.csv")
    paired = []
    for (sc,seed),group in df.groupby(["scenario","seed"]):
        g = group.set_index("controller")
        for base in ("fixed","rule"):
            for policy,r in g.iterrows():
                paired.append(dict(scenario=sc,seed=seed,controller=policy,baseline=base,**{
                    k:(r[k]-g.loc[base,k])*(100 if k in ("throughput","completed") else -100)/g.loc[base,k]
                    if pd.notna(g.loc[base,k]) and g.loc[base,k]!=0 else None for k in metrics}))
    save(dest/"improvement.csv",paired)
    pd.DataFrame(paired).groupby(["scenario","baseline","controller"])[metrics].agg(["mean","std"]).to_csv(dest/"improvement_summary.csv")

