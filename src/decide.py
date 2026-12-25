"""Turn predictions into numbers a revenue manager can act on."""
import numpy as np
import pandas as pd


def nightly(test, p):
    """One row per hotel and night: rooms booked, cancellations expected and cancellations that happened."""
    rows = []
    for (hotel, start, n), (pi, yi, adr) in zip(test[["hotel", "arrival_date", "nights"]].itertuples(index=False),
                                                 zip(p, test["is_canceled"], test["adr"])):
        for k in range(int(n)):
            rows.append((hotel, start + pd.Timedelta(days=k), pi, yi, adr))
    d = pd.DataFrame(rows, columns=["hotel", "night", "p", "cancelled", "adr"])
    return d.groupby(["hotel", "night"]).agg(booked=("p", "size"), expected=("p", "sum"),
                                             actual=("cancelled", "sum"), adr=("adr", "mean")).reset_index()


def overbooking(nights, forecast_col, share, walk_cost_multiple=1.5, runs=200, seed=0):
    """Sell extra rooms to cover `share` of the forecast cancellations, and simulate what happens.

    Assumptions (stated in the README): the hotel is full at the rooms it booked; each extra guest shows up
    with that night's average predicted show-up rate, drawn at random 200 times; a guest who arrives to no
    room costs 1.5 nights' price to relocate.
    """
    rng = np.random.default_rng(seed)
    show = (1 - nights["expected"] / nights["booked"]).clip(0.05, 1).to_numpy()
    extra = np.floor(share * nights[forecast_col].to_numpy() / show).astype(int)
    free = nights["actual"].to_numpy()                 # rooms freed by real cancellations
    adr = nights["adr"].to_numpy()
    out = []
    for _ in range(runs):
        arrive = rng.binomial(extra, show)
        filled, walked = np.minimum(arrive, free), np.clip(arrive - free, 0, None)
        out.append((filled.sum(), walked.sum(), (walked > 0).mean(),
                    (filled * adr).sum() - (walked * adr * walk_cost_multiple).sum()))
    f, w, o, r = np.mean(out, axis=0)
    return pd.Series({"extra_rooms_sold": extra.sum(), "empty_rooms_filled": f, "guests_walked": w,
                      "nights_oversold_pct": 100 * o, "net_revenue_eur": r})
