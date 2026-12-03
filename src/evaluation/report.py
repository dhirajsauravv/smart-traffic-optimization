"""Render a compact viva-ready report directly from experiment output tables."""
import hashlib
import json
import subprocess
import pandas as pd
from src.data_collection.episodes import location
from src.utils.config import ROOT,binary
from scripts.validation_setup import manifest

def report(c: dict):
    dest=location(c,"results")
    ev=pd.read_csv(dest/"evaluation.csv")
    gains=pd.read_csv(dest/"improvement.csv")
    ranks=pd.read_csv(dest/"rankings.csv")
    signals=pd.read_csv(dest/"decisions.csv")
    states=pd.read_csv(location(c,"processed")/"states.csv")
    actions=pd.read_csv(location(c,"processed")/"actions.csv")
    notes=(ROOT/"reports/figures"/c["profile"]/"observations.txt").read_text(encoding="utf-8")
    lines=[f"# Controller experiment · {c['profile']}","",notes,"",
        f"{ev.scenario.nunique()} evaluation scenarios × {ev.seed.nunique()} fresh demand seeds × four controllers. "
        f"Each run lasted {c['seconds']} s including {c['warmup']} s of warm-up. "
        "The table averages the matched scenario-seed runs with equal weight.","",
        "| Controller | Mean wait (s/vehicle) | Queue (vehicles) | Throughput (veh/h) | Mean unfinished |",
        "|---|---:|---:|---:|---:|"]
    for name,g in ev.groupby("controller"):
        lines.append(f"| {name} | {g.avg_wait.mean():.2f} | {g.avg_queue.mean():.2f} | {g.throughput.mean():.1f} | {g.unfinished.mean():.1f} |")
    average = ev.groupby("controller")[["avg_wait","throughput","unfinished"]].mean()
    lines.extend(["", f"{average.avg_wait.idxmin()} recorded the lowest mean wait. "
        f"{average.throughput.idxmax()} had the highest throughput and {average.unfinished.idxmin()} left the fewest trips unfinished.",
        "", "## Paired results", ""])
    for base in ("fixed","rule"):
        g=gains[(gains.controller=="xgb")&(gains.baseline==base)]
        worst=g.loc[g.avg_wait.idxmin()]
        lines.append(f"Against {base}, XGBoost had lower average waiting in {(g.avg_wait>0).sum()} of {len(g)} pairs. "
            f"Mean paired waiting improvement was {g.avg_wait.mean():.2f}%. Its weakest pair was "
            f"{worst.scenario}, seed {worst.seed}, with {worst.avg_wait:.2f}% waiting improvement.")
        pair = ev[(ev.scenario==worst.scenario)&(ev.seed==worst.seed)].set_index("controller")
        logs = signals[(signals.scenario==worst.scenario)&(signals.seed==worst.seed)]
        green = logs.groupby("policy").green.mean()
        lines.append(f"In that pair, XGBoost averaged {green['xgb']:.1f} s per green versus {green[base]:.1f} s for {base}, "
                     f"completed {pair.loc['xgb','completed']:.0f} versus {pair.loc[base,'completed']:.0f} trips in the window, "
                     f"and left {pair.loc['xgb','unfinished']:.0f} versus {pair.loc[base,'unfinished']:.0f} vehicles unfinished.")
        lines.append("")
    counts=signals[signals.policy=="xgb"].green.value_counts().sort_index()
    behavior = ("All decisions used one duration. A fixed controller at that duration would reproduce this action sequence. "
                "The measured gain in this run does not demonstrate state-dependent adaptation." if len(counts)==1 else
                f"The cost model used {len(counts)} distinct durations under the common safety constraints.")
    lines.extend(["## Decision diagnostics","",
        f"The duration model used {len(states)} labeled states across all partitions. The cost table had {len(actions)} candidate outcomes. "
        f"Mean held-out test regret was {ranks[ranks.split=='test'].regret.mean():.4f} normalized cost units. "
        f"The deployed cost model chose the following green durations (seconds × decisions): "+
        ", ".join(f"{k} × {v}" for k,v in counts.items())+".","",behavior,"",
        "Labels minimize a 120-second weighted objective by default. Evaluation measures individual traffic outcomes across an episode. "
        "A model can rank a candidate well and still increase mean waiting in closed loop. "
        "Each state uses one realized demand continuation. Decision regret measures ranking quality on those continuations. "
        "Inspect the held-out scenario panel and paired run variability before drawing general conclusions.","",
        "The scenario summary provides sample standard deviations across seeds. Per-seed improvements are paired. Blank percentages indicate a zero or unavailable baseline.",""])
    (ROOT/"reports"/f"{c['profile']}-results.md").write_text("\n".join(lines),encoding="utf-8")
    run={"settings":c,"packages":manifest(),"sumo":subprocess.check_output([binary("sumo"),"--version"],text=True).splitlines()[0]}
    sources = [location(c,"processed") / name for name in ("states.csv","actions.csv")]
    sources += [ROOT/"models"/c["profile"]/f"{name}.joblib" for name in ("rf","xgb")]
    sources += [location(c,"raw")/"observations.csv",dest/"evaluation.csv"]
    sources += [ROOT/"simulation/scenarios"/c["profile"]/f"{row.scenario}-{row.seed}"/"traffic.rou.xml"
                for row in ev[["scenario","seed"]].drop_duplicates().itertuples()]
    run["sha256"] = {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    (dest/"manifest.json").write_text(json.dumps(run,indent=2),encoding="utf-8")

