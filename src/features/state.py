"""Causal state encoder shared by label generation and deployed policies."""
from src.utils.config import DIRECTIONS
from src.simulation.demand import VEHICLES

def encode(sim) -> dict:
    r = sim.snapshot
    x = {k:v for k,v in r.items() if k[:2] in [d+"_" for d in DIRECTIONS]}
    x.update(phase=r["phase"],elapsed=r["elapsed"],upcoming=sim.upcoming,total_queue=r["total_queue"],
             density=sum(x[d+"_density"] for d in DIRECTIONS)/4)
    ns = x["N_count"]+x["S_count"]
    ew = x["E_count"]+x["W_count"]
    x.update(ns_ew_ratio=(ns+1)/(ew+1),imbalance=abs(ns-ew)/(ns+ew+1))
    for d in DIRECTIONS:
        for field in ("count","wait","speed","arrivals"):
            key = d+"_"+field
            x[key+"_rolling"] = sum(h[key] for h in sim.history)/len(sim.history)
        key = d+"_queue"
        elapsed = sim.t % sim.c["interval"] + (len(sim.history)-1)*sim.c["interval"]
        x[key+"_growth"] = (x[key]-sim.history[0][key])/max(1,elapsed)
        for v in VEHICLES:
            x[d+"_"+v+"_share"] = x[d+"_"+v]/max(1,x[d+"_count"])
    return x

from src.features.service import align_to_service
