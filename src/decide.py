"""Turn predictions into numbers a revenue manager can act on."""
import numpy as np
import pandas as pd

DAYS_AHEAD = 7      # extra rooms are decided one week before each night
NEARLY_FULL = 0.95  # below this the hotel still has rooms to sell, so overselling isn't needed


def booking_nights(df):
    """One row per booking and night stayed, with `row` pointing back to the booking."""
    n = df["nights"].astype(int).to_numpy()
    row = np.repeat(np.arange(len(df)), n)
    night_no = np.concatenate([np.arange(k) for k in n])
    out = df.iloc[row][["hotel", "arrival_date", "booked_on", "status_date", "is_canceled", "adr"]].reset_index(drop=True)
    out["night"] = out["arrival_date"] + pd.to_timedelta(night_no, unit="D")
    return out.assign(row=row)


def nightly(test, p):
    """One row per hotel and night: bookings ever made, cancellations expected and cancellations that happened."""
    d = booking_nights(test)
    d["p"] = np.asarray(p)[d["row"]]
    return d.groupby(["hotel", "night"]).agg(booked=("p", "size"), expected=("p", "sum"),
                                             actual=("is_canceled", "sum"), adr=("adr", "mean")).reset_index()


def rooms(df):
    """Rooms in each hotel. The data doesn't say, so use the most ever occupied on one night."""
    stayed = booking_nights(df[df["is_canceled"] == 0]).groupby(["hotel", "night"]).size()
    return stayed.groupby("hotel").max()


def still_live(df, day):
    """Bookings already made by `day` and not yet cancelled. The cancellation date is used only to know this."""
    return (df["booked_on"] <= day) & ((df["is_canceled"] == 0) | (df["status_date"] > day))


def week_ahead(df, forecasts, capacity, days=DAYS_AHEAD):
    """What each hotel had on its books `days` before each night, the late cancellations forecast, and what happened."""
    d = booking_nights(df)
    day = d["night"] - pd.Timedelta(days=days)
    live = still_live(d, day)
    d["live"], d["late"] = live, live & (d["is_canceled"] == 1)
    d["stayed"] = d["is_canceled"] == 0
    d["stayed_adr"] = d["adr"].where(d["stayed"])
    for name, p in forecasts.items():  # guests already in the hotel can't cancel
        d[name] = np.where(live & (d["arrival_date"] > day), np.asarray(p)[d["row"]], 0.0)
    out = d.groupby(["hotel", "night"]).agg(on_books=("live", "sum"), late_cancellations=("late", "sum"), stayed=("stayed", "sum"),
                                            adr=("stayed_adr", "mean"), **{n: (n, "sum") for n in forecasts}).reset_index()
    out["empty"] = (out["hotel"].map(capacity) - out["stayed"]).clip(lower=0)
    out["nearly_full"] = out["on_books"] >= NEARLY_FULL * out["hotel"].map(capacity)
    return out


def overbooking(nights, extra, show_rate, walk_cost_multiple=1.5, runs=200, seed=0):
    """Sell `extra` rooms per night (one number, or one per night) on top of the bookings the hotel really took.

    An extra guest can only fill a room that was really empty that night. Everyone else is turned away and
    costs 1.5 nights' price to relocate. Each extra guest shows up with probability `show_rate`, drawn 200 times.
    """
    rng = np.random.default_rng(seed)
    extra = np.broadcast_to(np.floor(extra).astype(int), len(nights))
    empty, adr = nights["empty"].to_numpy(), nights["adr"].to_numpy()
    out = []
    for _ in range(runs):
        arrive = rng.binomial(extra, show_rate)
        filled, walked = np.minimum(arrive, empty), np.clip(arrive - empty, 0, None)
        out.append((filled.sum(), walked.sum(), (walked > 0).mean(), (filled * adr).sum() - (walked * adr * walk_cost_multiple).sum()))
    f, w, o, r = np.mean(out, axis=0)
    return pd.Series({"extra_rooms_sold": extra.sum(), "empty_rooms_filled": f, "guests_walked": w,
                      "nights_oversold_pct": 100 * o, "net_revenue_eur": r})
