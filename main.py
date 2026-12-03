"""Academic traffic optimization command-line entry point."""
import argparse
import os
import sys
from pathlib import Path
from src.utils.config import ROOT,binary,settings

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices="setup generate-network generate-traffic collect-data generate-labels eda train evaluate simulate dashboard smoke full".split())
    parser.add_argument("--profile",choices=["smoke","full"],default="smoke")
    parser.add_argument("--config",type=Path)
    parser.add_argument("--scenario",default="moderate")
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--controller",choices=["fixed","rule","rf","xgb"],default="rule")
    parser.add_argument("--gui",action="store_true")
    args = parser.parse_args()
    cmd = args.command
    c = settings(cmd if cmd in ("smoke","full") else args.profile,args.config)
    if cmd=="setup":
        import importlib
        for pkg in ("traci","pandas","sklearn","xgboost","streamlit","plotly","seaborn","joblib"):
            print(pkg,importlib.import_module(pkg).__file__)
        for tool in ("sumo","netconvert","sumo-gui"):
            print(binary(tool))
        return
    if cmd=="dashboard":
        env = os.environ.copy()
        env["TRAFFIC_PROFILE"]=args.profile
        if args.config:
            env["TRAFFIC_CONFIG"]=str(args.config.resolve())
        from streamlit.web import cli
        os.environ.update(env)
        sys.argv=["streamlit","run",str(ROOT/"dashboard/app.py")]
        cli.main()
        return
    from src.simulation.network import build
    from src.simulation.demand import generate
    from src.data_collection.episodes import collect
    experiment = cmd in ("smoke","full")
    if experiment or cmd=="generate-network":
        print(build(c))
    if experiment or cmd=="generate-traffic":
        print(generate(c,args.scenario,args.seed,ROOT/"simulation/routes"))
    if experiment or cmd in ("collect-data","generate-labels"):
        collect(c,cmd!="collect-data")
    if experiment or cmd=="eda":
        from src.evaluation.analysis import explore
        print(explore(c))
    if experiment or cmd=="train":
        from src.models.train import train
        train(c)
    if experiment or cmd=="evaluate":
        from src.evaluation.compare import evaluate
        evaluate(c)
    if experiment or cmd in ("train","evaluate"):
        from src.evaluation.analysis import charts
        charts(c)
        if experiment or cmd=="evaluate":
            from src.evaluation.report import report
            report(c)
    if cmd=="simulate":
        from src.evaluation.compare import episode
        from src.models.train import load_model
        from src.data_collection.episodes import demand,save,location
        cfg = demand(c,args.scenario,args.seed)
        result,events = episode(c,args.scenario,args.seed,cfg,args.controller,load_model(c,args.controller,fallback=True),args.gui)
        save(location(c,"results")/"simulation_decisions.csv",events)
        print(result)

if __name__=="__main__":
    main()

