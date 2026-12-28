"""Load the bookings, fix data errors and keep only what is known when a booking is made."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"
RAW = ROOT / "data/hotels.csv"

# Columns that are only filled in after the outcome is known. Using them would make a model look
# far better than it can be on the day a booking arrives.
LEAKS = {
    "reservation_status": "is the outcome itself (Canceled / Check-Out / No-Show)",
    "reservation_status_date": "date of that outcome",
    "assigned_room_type": "set at check-in",
    "country": "confirmed at check-in; cancelled bookings keep a default, so 'Portugal' marks many of them",
    "booking_changes": "keeps counting changes until arrival or cancellation",
    "days_in_waiting_list": "can keep growing after booking",
    "required_car_parking_spaces": "not one booking with a parking request was cancelled, so it is recorded at arrival",
}
CATEGORICAL = ["hotel", "meal", "market_segment", "distribution_channel", "reserved_room_type",
               "deposit_type", "customer_type", "arrival_month"]
NUMERIC = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
           "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled", "adr",
           "total_of_special_requests", "has_agent", "has_company"]


def load(path=RAW):
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urlretrieve(URL, path)
    return pd.read_csv(path)


def clean(df):
    """Returns cleaned bookings and a log of every row removed."""
    log = [("Raw bookings", len(df))]
    df = df.copy()
    df["children"] = df["children"].fillna(0)
    df = df[(df["adults"] + df["children"] + df["babies"]) > 0]
    log.append(("Remove bookings with no guests", len(df)))
    df = df[(df["stays_in_weekend_nights"] + df["stays_in_week_nights"]) > 0]
    log.append(("Remove bookings with no nights", len(df)))
    df = df[(df["adr"] >= 0) & (df["adr"] < 1000)]
    log.append(("Remove negative or impossible prices (one booking at 5,400)", len(df)))
    df["arrival_date"] = pd.to_datetime(df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"]
                                        + "-" + df["arrival_date_day_of_month"].astype(str))
    df["booked_on"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["status_date"] = pd.to_datetime(df["reservation_status_date"])  # never a model input, see LEAKS
    df["arrival_month"] = df["arrival_date_month"]
    df["has_agent"] = df["agent"].notna().astype(int)
    df["has_company"] = df["company"].notna().astype(int)
    df["nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["revenue"] = df["adr"] * df["nights"]
    return df.reset_index(drop=True), pd.DataFrame(log, columns=["step", "bookings_left"])


def split(df, cutoff="2017-01-01"):
    """Train on arrivals before the cutoff, test on arrivals after it: the way the model would really be used."""
    train = df[df["arrival_date"] < cutoff]
    test = df[df["arrival_date"] >= cutoff]
    return train, test
