"""Grouped regression training, held-out prediction errors and decision regret."""
import json
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.data_collection.episodes import location, save
from src.features.service import align_to_service
from src.preprocessing.splits import partition
from src.utils.config import ROOT


def directory(c: dict) -> Path:
    return ROOT / "models" / c["profile"]


def fit(name: str, training: pd.DataFrame, columns: list[str], target: str) -> GridSearchCV:
    """Tune tree depth only, holding out every row of a seed together in each fold."""
    if name == "dummy":
        estimator = DummyRegressor()
        grid = {}
    elif name == "rf":
        estimator = RandomForestRegressor(n_estimators=80, random_state=9, n_jobs=1)
        grid = {"model__max_depth": [4, None]}
    else:
        from xgboost import XGBRegressor

        estimator = XGBRegressor(n_estimators=80, learning_rate=.06, n_jobs=1, random_state=9,
                                 objective="reg:squarederror")
        grid = {"model__max_depth": [2, 4]}

    encoder = ColumnTransformer(
        [("signal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["phase", "upcoming"])],
        remainder="passthrough", verbose_feature_names_out=False,
    )
    pipeline = Pipeline([
        ("service", FunctionTransformer(align_to_service)),
        ("encode", encoder),
        ("impute", SimpleImputer(strategy="median")),
        ("model", estimator),
    ])
    folds = GroupKFold(min(4, training.seed.nunique()))
    search = GridSearchCV(pipeline, grid, cv=folds, scoring="neg_mean_absolute_error", n_jobs=1)
    search.fit(training[columns], training[target], groups=training.seed)
    return search


def action_rankings(predictions: pd.DataFrame, split: str) -> list[dict]:
    """Compare costs only within a single decision, including tied cost ranks."""
    rows = []
    for (episode, time), group in predictions.groupby(["episode", "time"]):
        selected = group.loc[group.predicted.idxmin()]
        ranks = group.actual.rank()
        correlation = None
        if ranks.nunique() > 1 and group.predicted.nunique() > 1:
            correlation = ranks.corr(group.predicted.rank())
        best = group.actual.min()
        rows.append(dict(episode=episode, time=time, split=split, best=best, selected=selected.candidate,
                         regret=selected.actual - best, rank_correlation=correlation))
    return rows


def train(c: dict) -> None:
    """Fit training folds, persist full training-set pipelines and score held-out episodes."""
    dest = directory(c)
    dest.mkdir(parents=True, exist_ok=True)
    processed = location(c, "processed")
    results = location(c, "results")
    states = pd.read_csv(processed / "states.csv")
    features = states.columns.drop(["scenario", "seed", "episode", "time", "best_green"]).tolist()
    scores, predictions, importance, rankings = [], [], [], []

    for name in ("dummy", "rf", "xgb"):
        boosted = name == "xgb"
        source = pd.read_csv(processed / "actions.csv") if boosted else states
        frame = source.copy().assign(split=partition(source, c))
        columns = features + (["candidate"] if boosted else [])
        target = "cost" if boosted else "best_green"
        search = fit(name, frame[frame.split == "train"], columns, target)
        model = search.best_estimator_
        if name != "dummy":
            joblib.dump(model, dest / f"{name}.joblib")
            names = model.named_steps["encode"].get_feature_names_out()
            weights = model.named_steps["model"].feature_importances_
            importance.extend(dict(model=name, feature=k, importance=float(v)) for k, v in zip(names, weights))

        for split, subset in frame[frame.split != "train"].groupby("split"):
            pred = model.predict(subset[columns])
            actual = subset[target]
            scores.append(dict(
                model=name, split=split, rows=len(pred), mae=mean_absolute_error(actual, pred),
                rmse=np.sqrt(mean_squared_error(actual, pred)),
                r2=r2_score(actual, pred) if len(pred) > 1 else None,
                cv_mae=-search.best_score_, parameters=json.dumps(search.best_params_),
            ))
            part = subset[["episode", "scenario", "time"]].assign(
                model=name, split=split, actual=actual, predicted=pred,
                candidate=subset.candidate if boosted else None,
            )
            predictions.extend(part.to_dict("records"))
            if boosted:
                rankings.extend(action_rankings(part, split))

    for filename, rows in [("metrics", scores), ("predictions", predictions),
                           ("importance", importance), ("rankings", rankings)]:
        save(results / f"{filename}.csv", rows)


def load_model(c: dict, name: str, fallback: bool = False):
    """Load an evaluated model strictly or allow the live scheduler to fall back."""
    if name not in ("rf", "xgb"):
        return None
    path = directory(c) / f"{name}.joblib"
    try:
        return joblib.load(path)
    except Exception as error:
        if not fallback:
            raise RuntimeError(f"Could not load {path}. Run python main.py train --profile {c['profile']}") from error
        logging.warning("Model unavailable. Rule fallback enabled: %s", error)
        return None

