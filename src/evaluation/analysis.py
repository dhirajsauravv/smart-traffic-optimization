"""Generate reproducible, data-derived EDA and model diagnostics."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from src.utils.config import ROOT,DIRECTIONS
from src.data_collection.episodes import location
from src.simulation.demand import VEHICLES
from src.simulation.volume import scheduled_volumes

def explore(c):
    raw = pd.read_csv(location(c,"raw")/"observations.csv")
    states = pd.read_csv(location(c,"processed")/"states.csv")
    actions = pd.read_csv(location(c,"processed")/"actions.csv")
    folder = ROOT/"reports/figures"/c["profile"]
    folder.mkdir(parents=True,exist_ok=True)
    long = pd.concat([raw[["scenario","episode","time"]].assign(direction=d,**{
        k:raw[d+"_"+k] for k in ["density","count","queue","speed","wait","arrivals",*VEHICLES]}) for d in DIRECTIONS])
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout="constrained")
    long[["density","speed","queue"]].hist(ax=axes[0],bins=20)
    sns.scatterplot(data=long,x="density",y="wait",hue="direction",ax=axes[1,0],s=8)
    sns.scatterplot(data=long,x="queue",y="wait",ax=axes[1,1],s=8)
    sns.boxplot(data=long,x="direction",y="queue",ax=axes[1,2])
    fig.savefig(folder/"traffic.png"); plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(16,9),layout="constrained")
    sns.heatmap(long[["count","queue","density","speed","wait","arrivals"]].corr(),annot=True,fmt=".2f",ax=axes[0,0])
    long.groupby("direction").arrivals.mean().plot.bar(ax=axes[0,1],title="Mean entries per second")
    episodes = raw[["scenario","seed"]].drop_duplicates().itertuples(index=False,name=None)
    volumes = pd.DataFrame(scheduled_volumes(c,episodes))
    volumes.groupby("vehicle_type").trips.sum().plot.bar(ax=axes[0,2],title="Scheduled trips by class")
    raw.groupby(["time","scenario"]).total_queue.mean().unstack().plot(ax=axes[1,0],title="Mean incoming queue")
    states.best_green.value_counts().sort_index().plot.bar(ax=axes[1,1],title="Best evaluated green (s)")
    sns.boxplot(data=actions,x="candidate",y="cost",ax=axes[1,2])
    fig.savefig(folder/"decisions.png"); plt.close(fig)
    q1,q3 = long.queue.quantile([.25,.75])
    summary = raw.groupby("scenario").total_queue.mean().sort_values()
    notes = (f"{len(raw)} snapshots cover {raw.episode.nunique()} episodes. Mean sampled queues range from "
             f"{summary.iloc[0]:.2f} vehicles ({summary.index[0]}) to {summary.iloc[-1]:.2f} ({summary.index[-1]}). "
             f"{(long.queue>q3+1.5*(q3-q1)).sum()} approach observations exceed the upper queue IQR fence. "
             f"The most frequent lowest-cost duration is {states.best_green.mode().iloc[0]} s across {len(states)} "
             f"decision states and {len(actions)} candidate evaluations. Ties select the shorter duration.")
    (folder/"observations.txt").write_text(notes,encoding="utf-8")
    return notes

def charts(c):
    folder = ROOT/"reports/figures"/c["profile"]
    folder.mkdir(parents=True,exist_ok=True)
    dest = location(c,"results")
    predictions = pd.read_csv(dest/"predictions.csv")
    importance = pd.read_csv(dest/"importance.csv")
    for name in ["rf","xgb"]:
        sub = predictions[predictions.model==name]
        fig,axes = plt.subplots(1,3,figsize=(14,4),layout="constrained")
        sns.scatterplot(data=sub,x="actual",y="predicted",hue="split",ax=axes[0])
        lo,hi = np.nanmin(sub[["actual","predicted"]]),np.nanmax(sub[["actual","predicted"]])
        axes[0].plot([lo,hi],[lo,hi],"k--")
        axes[1].scatter(sub.predicted,sub.actual-sub.predicted)
        axes[1].axhline(0,color="black"); axes[1].set(xlabel="Prediction",ylabel="Observed minus predicted")
        importance[importance.model==name].nlargest(10,"importance").sort_values("importance").plot.barh(
            x="feature",y="importance",ax=axes[2],legend=False)
        fig.savefig(folder/f"{name}.png"); plt.close(fig)
    if (dest/"evaluation.csv").exists():
        df = pd.read_csv(dest/"evaluation.csv")
        fig,axes = plt.subplots(1,3,figsize=(14,4),layout="constrained")
        for ax,metric in zip(axes,["avg_wait","avg_queue","throughput"]):
            df.groupby(["scenario","controller"])[metric].mean().unstack().plot.bar(ax=ax,title=metric)
        fig.savefig(folder/"comparison.png"); plt.close(fig)

