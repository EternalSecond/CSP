"""Tune and evaluate a seven-day COVID case forecast on historical reports."""

from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

CSV_PATH = Path(__file__).with_name("covid_data.csv")
CASE_RATE = "new_cases_smoothed_per_million"
HORIZON = timedelta(days=7)
KEYS = ["iso_code", "date"]


def load_forecast_data():
    columns = [
        *KEYS,
        "continent",
        CASE_RATE,
        "new_deaths_smoothed_per_million",
        "population_density",
        "median_age",
    ]
    data = pd.read_csv(CSV_PATH, usecols=columns)
    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="coerce")
    data = data.dropna(subset=[*KEYS, "continent", CASE_RATE]).drop_duplicates()
    if data.duplicated(KEYS).any():
        raise ValueError("Conflicting data for the same country and date")
    data = data.drop(columns="continent")

    rates = data[[*KEYS, CASE_RATE]]
    future = rates.assign(date=rates["date"] - HORIZON).rename(
        columns={CASE_RATE: "target"}
    )
    previous = rates.assign(date=rates["date"] + HORIZON).rename(
        columns={CASE_RATE: "cases_7_days_ago"}
    )
    data = data.merge(future, on=KEYS, validate="one_to_one")
    data = data.merge(previous, on=KEYS, how="left", validate="one_to_one")
    return data.sort_values(["date", "iso_code"], ignore_index=True)


def temporal_folds(issue_dates):
    unique_dates = pd.DatetimeIndex(issue_dates.unique()).sort_values()
    splitter = TimeSeriesSplit(n_splits=5)
    for train_days, validation_days in splitter.split(unique_dates):
        first_validation = unique_dates[validation_days[0]]
        # Training outcomes must occur before the first validation forecast.
        train_days = unique_dates[train_days]
        train_days = train_days[train_days + HORIZON < first_validation]
        train_rows = np.flatnonzero(issue_dates.isin(train_days))
        validation_rows = np.flatnonzero(issue_dates.isin(unique_dates[validation_days]))
        yield train_rows, validation_rows


def print_metrics(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = root_mean_squared_error(actual, predicted)
    print(f"{name:<24} MAE = {mae:8.3f}   RMSE = {rmse:8.3f}")
    return {"MAE": mae, "RMSE": rmse}


def evaluate_classifiers(train_x, test_x, train, test, folds):
    # 1 means the case rate rises after seven days. 0 covers a drop or no change.
    train_labels = (train["target"] > train[CASE_RATE]).astype(int)
    test_labels = (test["target"] > test[CASE_RATE]).astype(int)
    models_clf = {
        "Logistic Regression": (
            make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=1000)),
            {"logisticregression__C": [0.1, 1.0]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {"max_depth": [5, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=4),
            {"max_depth": [10, 20], "n_estimators": [50, 100]},
        ),
        "k-NN": (
            make_pipeline(
                SimpleImputer(),
                StandardScaler(),
                KNeighborsClassifier(algorithm="kd_tree", n_jobs=4),
            ),
            {"kneighborsclassifier__n_neighbors": [5, 15]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(early_stopping=False, random_state=42),
            {"max_iter": [80, 150]},
        ),
    }
    print(f"Classification target: case rate rises after {HORIZON.days} days", flush=True)
    print(
        f"Rise prevalence: train {train_labels.mean():.1%}, test {test_labels.mean():.1%}",
        flush=True,
    )
    results = {}
    for name, (model, param_grid) in models_clf.items():
        print(f"Searching {name} on {len(folds)} temporal folds...", flush=True)
        search = GridSearchCV(
            model, param_grid, cv=folds, scoring="balanced_accuracy", error_score="raise"
        )
        search.fit(train_x, train_labels)
        predicted = search.predict(test_x)
        scores = {
            "CV balanced accuracy": search.best_score_,
            "Test balanced accuracy": balanced_accuracy_score(test_labels, predicted),
            "Test F1": f1_score(test_labels, predicted, zero_division=0),
        }
        results[name] = scores
        print(f"  Best parameters: {search.best_params_}")
        score_summary = "   ".join(f"{metric} = {score:.3f}" for metric, score in scores.items())
        print(f"  {score_summary}", flush=True)
    return results


def plot_metrics(classification, regression):
    _, (clf_ax, reg_ax) = plt.subplots(
        2, 1, figsize=(10, 7), height_ratios=(2, 1), layout="constrained"
    )
    clf_scores = pd.DataFrame.from_dict(classification, orient="index") * 100
    clf_scores.plot.barh(ax=clf_ax, color=("#65758B", "#007F83", "#3B63B8"), width=0.8)
    clf_ax.set(xlim=(0, 110), xticks=range(0, 101, 20))
    clf_ax.set_title("Класифікація зростання випадків за 7 днів", pad=30)
    clf_ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    for bars in clf_ax.containers:
        clf_ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)

    reg_scores = pd.DataFrame.from_dict(regression, orient="index")
    reg_scores.plot.barh(ax=reg_ax, color=("#007F83", "#3B63B8"), width=0.75)
    reg_ax.set_xlabel("Випадки на мільйон")
    reg_ax.set_title("Похибка прогнозу за 7 днів на тесті", pad=30)
    reg_ax.margins(x=0.18)
    for bars in reg_ax.containers:
        reg_ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)

    for ax in (clf_ax, reg_ax):
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
    plt.show()


def main():
    data = load_forecast_data()
    dates = data["date"].drop_duplicates().reset_index(drop=True)
    test_start = dates.iloc[int(len(dates) * 0.8)]
    train = data.loc[data["date"] + HORIZON < test_start].reset_index(drop=True)
    test = data.loc[data["date"] >= test_start]
    features = [
        CASE_RATE,
        "cases_7_days_ago",
        "new_deaths_smoothed_per_million",
        "population_density",
        "median_age",
    ]
    folds = list(temporal_folds(train["date"]))
    print(f"Training rows: {len(train):,}   Test rows: {len(test):,}", flush=True)
    print(f"Countries/territories: {data['iso_code'].nunique()}", flush=True)
    print(
        f"Test forecast dates: {test['date'].min():%Y-%m-%d} to "
        f"{test['date'].max():%Y-%m-%d}",
        flush=True,
    )
    train_x, test_x = train[features], test[features]
    with threadpool_limits(limits=4):
        classification = evaluate_classifiers(train_x, test_x, train, test, folds)
        regressor = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=80,
            min_samples_leaf=150,
            early_stopping=False,
            random_state=42,
        )
        regressor.fit(train_x, train["target"])
        prediction = regressor.predict(test_x)

    print("\nNumerical forecast: new cases per million")
    regression = {
        name: print_metrics(name, test["target"], predicted)
        for name, predicted in {
            "Gradient Boosting": prediction,
            "Persistence baseline": test[CASE_RATE],
        }.items()
    }
    plot_metrics(classification, regression)


if __name__ == "__main__":
    main()
