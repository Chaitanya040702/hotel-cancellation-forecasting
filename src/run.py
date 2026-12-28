"""Run everything: clean, train, test, decide, chart."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

from decide import DAYS_AHEAD, nightly, overbooking, rooms, still_live, week_ahead
from model import boosted, fit_leaky, logistic, scores, segment_rate
from prepare import CATEGORICAL, LEAKS, NUMERIC, clean, load, split

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY, INK, ORANGE = "#257de0", "#9aa3ad", "#191919", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc"})
FEATS = NUMERIC + CATEGORICAL


def main():
    df, log = clean(load())
    log.to_csv(ROOT / "results/cleaning_log.csv", index=False)
    train, test = split(df)
    y = test["is_canceled"].to_numpy()

    lr, gb = logistic().fit(train[FEATS], train["is_canceled"]), boosted().fit(train[FEATS], train["is_canceled"])
    preds = {"Segment average (no model)": segment_rate(train, test),
             "Logistic regression": lr.predict_proba(test[FEATS])[:, 1],
             "Gradient boosting": gb.predict_proba(test[FEATS])[:, 1]}
    leaky = fit_leaky(train, test)
    table = pd.DataFrame({k: scores(y, v) for k, v in preds.items()}).T
    table.loc["Gradient boosting with leaking columns (not usable)"] = scores(y, leaky)
    table.to_csv(ROOT / "results/model_scores.csv")
    p = preds["Gradient boosting"]

    # What drives the prediction
    imp = permutation_importance(gb, test[FEATS].sample(8000, random_state=0), y=test.loc[test.sample(8000, random_state=0).index, "is_canceled"],
                                 scoring="roc_auc", n_repeats=3, random_state=0)
    drivers = pd.Series(imp.importances_mean, index=FEATS).sort_values(ascending=False).round(4)
    drivers.rename("auc_drop_when_shuffled").to_csv(ROOT / "results/drivers.csv")

    # Nightly forecast of all cancellations
    nights = nightly(test, p)
    seg = nightly(test, preds["Segment average (no model)"]).rename(columns={"expected": "expected_segment"})
    nights = nights.merge(seg[["hotel", "night", "expected_segment"]], on=["hotel", "night"])
    # Early January misses guests who arrived in December, and stays past August run beyond the data
    nights = nights[(nights["night"] >= "2017-01-15") & (nights["night"] < "2017-09-01")]
    nights.to_csv(ROOT / "results/nightly_forecast.csv", index=False)
    err = {name: float((nights[col] - nights["actual"]).abs().sum() / nights["actual"].sum())
           for name, col in [("model", "expected"), ("segment_average", "expected_segment")]}

    # Overbooking, decided a week ahead. Most cancelled rooms are resold long before the night, so only bookings
    # still live a week before matter, and only on nights that are nearly full.
    late = train[still_live(train, train["arrival_date"] - pd.Timedelta(days=DAYS_AHEAD))]
    late_test = test[still_live(test, test["arrival_date"] - pd.Timedelta(days=DAYS_AHEAD))]
    late_model = boosted().fit(late[FEATS], late["is_canceled"])
    capacity = rooms(train)
    show = 1 - train[train["lead_time"] <= DAYS_AHEAD].groupby("hotel")["is_canceled"].mean()
    ahead = week_ahead(df, {"model": late_model.predict_proba(df[FEATS])[:, 1], "segment": segment_rate(late, df)}, capacity)
    past = ahead[(ahead["night"] >= "2016-01-01") & (ahead["night"] < "2017-01-01")]
    ahead = ahead[(ahead["night"] >= "2017-01-15") & (ahead["night"] < "2017-09-01")]
    ahead.round(3).to_csv(ROOT / "results/week_ahead.csv", index=False)
    policies, resale = [], {}
    for hotel, g in ahead.groupby("hotel"):
        busy, busy_2016 = g[g["nearly_full"]], past[(past["hotel"] == hotel) & past["nearly_full"]]
        # The fixed number is chosen on 2016 nights and then tested on 2017
        best = max(range(1, 11), key=lambda k: overbooking(busy_2016, k, show[hotel])["net_revenue_eur"])
        resale[hotel] = {"rooms": int(capacity[hotel]), "nights": len(g), "nights_nearly_full": len(busy), "nearly_full_nights_2016": len(busy_2016),
                         "cancelled_room_nights": int(nights.loc[nights["hotel"] == hotel, "actual"].sum()),
                         "cancelled_in_last_week": int(g["late_cancellations"].sum()), "empty_room_nights": int(g["empty"].sum()),
                         "empty_on_nearly_full_nights": int(busy["empty"].sum()), "fixed_extra_rooms_chosen_on_2016": best}
        options = [("Fixed number", k, k) for k in range(0, 11)]
        options += [(name, s, s * busy[col]) for name, col in [("Model", "model"), ("Segment average", "segment")] for s in (0.25, 0.5, 0.75, 1.0)]
        for name, setting, extra in options:
            policies.append({"hotel": hotel, "policy": name, "setting": setting, **overbooking(busy, extra, show[hotel]).round(1).to_dict()})
    policies = pd.DataFrame(policies)
    policies.to_csv(ROOT / "results/overbooking_policies.csv", index=False)

    summary = {"bookings_after_cleaning": len(df), "train_bookings": len(train), "test_bookings": len(test),
               "test_period": f"{test['arrival_date'].min():%d %b %Y} to {test['arrival_date'].max():%d %b %Y}",
               "test_cancel_rate_pct": round(100 * y.mean(), 1),
               "revenue_cancelled_in_test": round(float(test.loc[test["is_canceled"] == 1, "revenue"].sum())),
               "nightly_error_pct": {k: round(100 * v, 1) for k, v in err.items()},
               "resale": resale,
               "late_cancellation_scores": {"model": scores(late_test["is_canceled"], late_model.predict_proba(late_test[FEATS])[:, 1]),
                                            "segment_average": scores(late_test["is_canceled"], segment_rate(late, late_test))},
               "scores": table.to_dict(orient="index"),
               "top_drivers": drivers.head(8).to_dict()}
    (ROOT / "results/summary.json").write_text(json.dumps(summary, indent=2, default=str))
    charts(table, y, p, nights, drivers)
    print(json.dumps(summary, indent=2, default=str)); print(policies.to_string())


def save(fig, name):
    fig.savefig(ROOT / "images" / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def charts(table, y, p, nights, drivers):
    # 1. Honest models vs the leaky one
    t = table["auc"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    colors = [GREY if "leaking" in i else BLUE for i in t.index]
    bars = ax.barh(t.index, t.values, 0.55, color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xlim(0.5, 1)
    ax.set_xlabel("AUC on 2017 bookings (1.0 = perfect ranking, 0.5 = guessing)", color="#666")
    ax.set_title("Leaking columns inflate the score", loc="left", fontweight="bold")
    save(fig, "model_comparison.png")

    # 2. Calibration: can the probabilities be trusted as rates?
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
    ax.plot(mean, frac, "o-", color=BLUE, lw=2, ms=6)
    ax.set(xlabel="Predicted chance of cancelling", ylabel="Share that actually cancelled", xlim=(0, 1), ylim=(0, 1))
    ax.set_title("2017 cancellations run a little above\nthe predicted rates", loc="left", fontweight="bold")
    save(fig, "calibration.png")

    # 3. Weekly cancellations: forecast vs actual, City Hotel
    c = nights[nights["hotel"] == "City Hotel"].set_index("night")[["actual", "expected", "expected_segment"]].resample("W").sum()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(c.index, c["actual"], color=INK, lw=2, label="Actual")
    ax.plot(c.index, c["expected"], color=BLUE, lw=2, label="Model forecast")
    ax.plot(c.index, c["expected_segment"], color=ORANGE, lw=1.6, ls="--", label="Segment average")
    ax.set_ylabel("Room-nights cancelled per week", color="#666")
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title("City Hotel, 2017: cancelled room-nights per week", loc="left", fontweight="bold")
    save(fig, "weekly_forecast.png")

    # 4. Drivers
    d = drivers.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh([{"adr": "price per night"}.get(n, n.replace("_", " ")) for n in d.index], d.values, 0.55, color=BLUE)
    ax.set_xlabel("Drop in AUC when the column is shuffled", color="#666")
    ax.set_title("What drives the prediction", loc="left", fontweight="bold")
    save(fig, "drivers.png")


if __name__ == "__main__":
    main()
