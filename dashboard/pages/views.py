"""Presentation views for real observations and held-out model results."""
import json
import os
import subprocess
import sys
import time
from uuid import uuid4
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dashboard.components.ipc import publish,read
from src.utils.config import ROOT,DIRECTIONS,settings,validate
from src.data_collection.episodes import location
from src.models.train import directory
from src.simulation.volume import scheduled_volumes

METRICS = {
    "avg_wait":"Average wait (s/vehicle)", "total_wait":"Total wait (vehicle-s)",
    "avg_queue":"Mean queue (vehicles)", "max_queue":"Maximum queue (vehicles)",
    "avg_travel":"Completed-trip travel time (s)", "avg_time_loss":"Mean time loss (s/vehicle)",
    "total_time_loss":"Total time loss (vehicle-s)", "throughput":"Throughput (vehicles/h)",
    "completed":"Completed trips", "unfinished":"Unfinished trips", "pending":"Waiting for insertion",
    "pending_delay_s":"Pending insertion delay (vehicle-s)", "avg_insertion_delay":"Mean insertion delay (s)",
    "max_wait":"Maximum approach wait (s)", "p95_wait":"95th percentile wait (s)", "co2_g":"CO₂ (g)",
}

def config():
    return settings(os.getenv("TRAFFIC_PROFILE","smoke"),os.getenv("TRAFFIC_CONFIG"))

def table(group,name,cmd):
    path = location(config(),group)/(name+".csv")
    if not path.exists():
        st.info(f"Generate this dataset with python main.py {cmd}.")
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        st.warning(f"Unable to read {path.name}: {error}. Regenerate with python main.py {cmd}.")
        return pd.DataFrame()

def overview():
    st.title("Smart traffic signal optimization")
    st.write("A four-way Indian-style intersection · CDAC Data Science and Artificial Intelligence")
    st.markdown("Adjust green time to reduce waiting, queues and time loss while serving every approach. All controllers use the same protected phase sequence.")
    st.graphviz_chart('digraph G {rankdir=LR; "Seeded demand" -> SUMO -> "TraCI state" -> "Action costs" -> "Safety controller" -> SUMO;}')
    st.markdown("**Fixed-time** requests a constant duration. **Rule-based** responds to queue, density and waiting. **Random Forest** estimates the best evaluated duration. **XGBoost** scores each feasible duration and selects its lowest predicted cost.")
    raw=table("raw","observations","collect-data")
    if len(raw):
        a,b,d=st.columns(3)
        a.metric("Episodes",raw.episode.nunique()); b.metric("Observations",len(raw)); d.metric("Scenarios",raw.scenario.nunique())
    ev=table("results","evaluation","evaluate")
    if len(ev):
        st.subheader("Closed-loop performance")
        st.dataframe(ev.groupby("controller")[["avg_wait","avg_queue","throughput","unfinished"]].mean().rename(columns=METRICS),width="stretch")

def analytics():
    st.title("Traffic analytics")
    df=table("raw","observations","collect-data")
    if df.empty: return
    selected=st.multiselect("Scenarios",df.scenario.unique(),default=list(df.scenario.unique()))
    df=df[df.scenario.isin(selected)]
    if df.empty: return
    long=pd.concat([df[["scenario","time"]].assign(direction=d,count=df[d+"_count"],queue=df[d+"_queue"],wait=df[d+"_wait"]) for d in DIRECTIONS])
    st.plotly_chart(px.box(long,x="direction",y="count",color="scenario",title="Incoming vehicles per approach"))
    trend=df.groupby(["scenario","time"],as_index=False).total_queue.mean()
    st.plotly_chart(px.line(trend,x="time",y="total_queue",color="scenario",title="Mean queue over time"))
    episodes = df[["scenario","seed"]].drop_duplicates().itertuples(index=False,name=None)
    volume = pd.DataFrame(scheduled_volumes(config(),episodes))
    st.plotly_chart(px.bar(volume,x="direction",y="trips",color="vehicle_type",title="Scheduled trips by vehicle class and approach"))
    st.plotly_chart(px.imshow(df[["total_queue","total_count","current_wait","pending","throughput"]].corr(),text_auto=".2f",title="Correlation across selected snapshots"))
    st.dataframe(df.head(200)); st.dataframe(df.describe().T)

def models():
    st.title("Model analytics")
    metrics=table("results","metrics","train")
    if metrics.empty:return
    st.caption("Duration errors are measured in seconds. XGBoost errors and decision regret use normalized traffic-cost units.")
    st.dataframe(metrics)
    name=st.radio("Model",["xgb","rf"],horizontal=True)
    pred=table("results","predictions","train")
    if pred.empty:return
    pred=pred.query("model == @name").copy()
    pred["residual"]=pred.actual-pred.predicted
    st.plotly_chart(px.scatter(pred,x="actual",y="predicted",color="split"))
    st.plotly_chart(px.scatter(pred,x="predicted",y="residual",color="split"))
    imp=table("results","importance","train")
    if imp.empty:return
    imp=imp.query("model == @name").nlargest(12,"importance")
    st.plotly_chart(px.bar(imp,x="importance",y="feature",orientation="h"))
    if name=="xgb":
        ep=st.selectbox("Held-out episode",pred.episode.unique())
        subset=pred[pred.episode==ep]
        t=st.selectbox("Decision time (s)",subset.time.unique())
        state=subset[subset.time==t].sort_values("candidate")
        st.plotly_chart(px.line(state,x="candidate",y=["actual","predicted"],markers=True))
        selected=state.loc[state.predicted.idxmin()]
        st.write(f"Lowest predicted cost selects {selected.candidate:.0f} seconds. Its measured regret is {selected.actual-state.actual.min():.4f}.")
    else:
        st.write("At deployment, the safety controller rounds the regression output to the nearest feasible green duration.")

def comparison():
    st.title("Controller comparison")
    ev=table("results","evaluation","evaluate")
    if ev.empty:return
    scenarios=st.multiselect("Evaluation scenarios",ev.scenario.unique(),default=list(ev.scenario.unique()))
    subset=ev[ev.scenario.isin(scenarios)]
    metric=st.selectbox("Performance measure",list(ev.columns[3:]),format_func=lambda key: METRICS.get(key,key))
    st.plotly_chart(px.box(subset,x="controller",y=metric,color="scenario",points="all",labels=METRICS))
    st.dataframe(subset)
    gain=table("results","improvement","evaluate")
    if gain.empty:return
    base=st.radio("Improvement relative to",["fixed","rule"],horizontal=True)
    st.dataframe(gain[(gain.baseline==base)&gain.scenario.isin(scenarios)])
    st.download_button("Download evaluation CSV",subset.to_csv(index=False),"evaluation.csv")
    st.download_button("Download paired improvements",gain.to_csv(index=False),"improvement.csv")

def configuration():
    st.title("Simulation configuration")
    st.caption("Traffic and signal settings apply to the next live run. Export changed objective weights and regenerate labels and models to use them in optimization.")
    c=st.session_state.get("live_settings",config()).copy()
    with st.form("configuration"):
        for k,label in [("min_green","Minimum green (s)"),("max_green","Maximum green (s)"),("yellow","Yellow (s)"),("all_red","All red (s)"),("seconds","Episode length (s)")]:
            c[k]=int(st.number_input(label,min_value=1,value=c[k]))
        seed=int(st.number_input("Live seed",min_value=0,value=st.session_state.get("live_seed",11)))
        c["arrival"]=st.selectbox("Arrival pattern",["poisson","periodic"],index=int(c["arrival"]=="periodic"))
        edits={}
        for k,label in [("rates","Hourly demand by scenario in NESW order"),("mix","Vehicle type weights"),("turns","Left, straight and right weights per approach"),("weights","Objective weights")]:
            edits[k]=st.text_area(label,json.dumps(c[k],indent=1),height=100)
        if st.form_submit_button("Apply settings"):
            try:
                c.update({k:json.loads(v) for k,v in edits.items()})
                validate(c)
                st.session_state.live_settings=c;st.session_state.live_seed=seed
                st.success("Applied to next live run.")
            except (ValueError,KeyError,TypeError) as e:
                st.error(str(e))
    if "live_settings" in st.session_state:
        out=dict(st.session_state.live_settings)
        out["profiles"]={**out["profiles"],out["profile"]:{**out["profiles"][out["profile"]],"seconds":out["seconds"]}}
        st.download_button("Export configuration",json.dumps(out,indent=2),"experiment.json")

def display(frame,c):
    phase=int(frame["phase"])
    a,b,d=st.columns(3)
    a.metric("Simulation time",f"{int(frame['time'])} s")
    b.metric("Phase",DIRECTIONS[phase//3]+" · "+["green","yellow","all red"][phase%3])
    d.metric("Interval remaining",f"{frame['remaining']} s" if "remaining" in frame else "Unavailable")
    length=c["road_m"]
    fig=go.Figure()
    for x,y in [([0,2*length],[length,length]),([length,length],[0,2*length])]:
        fig.add_trace(go.Scatter(x=x,y=y,mode="lines",line=dict(color="#424e60",width=18),hoverinfo="skip"))
    pos=frame.get("positions",[])
    if pos:
        fig.add_trace(go.Scatter(x=[p[0] for p in pos],y=[p[1] for p in pos],mode="markers",marker=dict(size=6,color="#38bdf8"),name="Vehicles"))
    colors=["#fb5757"]*4
    colors[phase//3]=["#28c48a","#ffba42","#fb5757"][phase%3]
    fig.add_trace(go.Scatter(x=[length,length+18,length,length-18],y=[length+18,length,length-18,length],
        text=list(DIRECTIONS),mode="markers+text",textposition="top center",marker=dict(size=12,color=colors)))
    fig.update_layout(height=350,showlegend=False,margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(visible=False),yaxis=dict(visible=False,scaleanchor="x"))
    st.plotly_chart(fig,key="intersection")
    approaches = pd.DataFrame([{k:frame[d+"_"+k] for k in ("count","queue","density","wait")} for d in DIRECTIONS], index=list(DIRECTIONS))
    st.dataframe(approaches.rename(columns={"count":"Vehicles","queue":"Halted vehicles","density":"Vehicles / lane-km","wait":"Current wait (vehicle-s)"}))

def live():
    st.title("Live intersection")
    mode=st.radio("Source",["Live worker","Recorded observations"],horizontal=True)
    c=st.session_state.get("live_settings",config())
    if mode=="Recorded observations":
        previous = st.session_state.get("folder")
        sources = ["Collection dataset"]
        if previous and (previous/"replay.csv").exists() and (previous/"replay.csv").stat().st_size:
            sources.append("Last live session")
        source = st.selectbox("Replay source", sources)
        if source == "Last live session":
            raw = pd.read_csv(previous/"replay.csv")
            c = read(previous/"job.json")["settings"]
        else:
            raw = table("raw","observations","collect-data")
            c = config()
        if raw.empty:return
        ep=st.selectbox("Episode",raw.episode.unique())
        frames=raw[raw.episode==ep]
        t=st.select_slider("Simulation time",options=frames.time.tolist())
        frame = frames[frames.time==t].iloc[0].to_dict()
        if isinstance(frame.get("positions"), str):
            frame["positions"] = json.loads(frame["positions"])
        display(frame, c)
        return
    scenario=st.selectbox("Scenario",list(c["rates"]))
    available=["fixed","rule"]+[n for n in ("rf","xgb") if (directory(c)/f"{n}.joblib").exists()]
    policy=st.selectbox("Controller",available)
    if len(available)<4:st.caption("Train ML controllers with python main.py train.")
    speed=st.slider("Simulated seconds per second",1,30,10)
    proc=st.session_state.get("worker")
    running=proc is not None and proc.poll() is None
    if st.button("Start",disabled=running):
        folder=ROOT/".runtime"/uuid4().hex
        folder.mkdir(parents=True)
        publish(folder/"job.json",dict(settings=c,scenario=scenario,controller=policy,seed=st.session_state.get("live_seed",11)))
        publish(folder/"control.json",dict(mode="run",speed=speed,heartbeat=time.time()))
        with (folder/"worker.log").open("w") as log:
            st.session_state.worker=subprocess.Popen([sys.executable,"-m","dashboard.worker",str(folder)],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        st.session_state.folder=folder
        st.session_state.mode="run"
        st.rerun()
    if "folder" not in st.session_state:return
    folder=st.session_state.folder
    controls=st.columns(3)
    for col,label,command in zip(controls,["Pause","Resume","Stop"],["pause","run","stop"]):
        if col.button(label,disabled=not running):
            st.session_state.mode=command
    @st.fragment(run_every=1)
    def monitor():
        if proc and proc.poll() is None:
            publish(folder/"control.json",dict(mode=st.session_state.mode,speed=speed,heartbeat=time.time()))
        elif (folder/"status.json").exists():
            msg=read(folder/"status.json")
            (st.success if msg["ok"] else st.error)(msg["message"])
            if running:st.rerun()
        elif proc:
            st.error("Worker exited. See "+str(folder/"worker.log"))
        if (folder/"frame.json").exists():
            display(read(folder/"frame.json"),read(folder/"job.json")["settings"])
    monitor()

