import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from decide import nightly, overbooking
from prepare import CATEGORICAL, LEAKS, NUMERIC, clean, split


def bookings(**over):
    base = dict(hotel="City Hotel", is_canceled=0, lead_time=10, arrival_date_year=2016, arrival_date_month="December",
                arrival_date_day_of_month=30, stays_in_weekend_nights=1, stays_in_week_nights=1, adults=2, children=0.0,
                babies=0, meal="BB", country="PRT", market_segment="Online TA", distribution_channel="TA/TO",
                is_repeated_guest=0, previous_cancellations=0, previous_bookings_not_canceled=0, reserved_room_type="A",
                assigned_room_type="A", booking_changes=0, deposit_type="No Deposit", agent=9.0, company=np.nan,
                days_in_waiting_list=0, customer_type="Transient", adr=100.0, required_car_parking_spaces=0,
                total_of_special_requests=0, reservation_status="Check-Out", reservation_status_date="2017-01-01")
    base.update(over)
    return base


def test_clean_removes_impossible_bookings():
    df = pd.DataFrame([bookings(), bookings(adults=0), bookings(stays_in_week_nights=0, stays_in_weekend_nights=0),
                       bookings(adr=-5), bookings(adr=5400), bookings(children=np.nan)])
    out, log = clean(df)
    assert len(out) == 2 and log["bookings_left"].iloc[-1] == 2
    assert out["revenue"].iloc[0] == 200


def test_no_leaking_column_is_a_model_input():
    assert not set(LEAKS) & set(NUMERIC + CATEGORICAL)


def test_split_is_by_arrival_date():
    df, _ = clean(pd.DataFrame([bookings(), bookings(arrival_date_year=2017, arrival_date_month="January")]))
    train, test = split(df)
    assert train["arrival_date"].max() < test["arrival_date"].min()


def test_nightly_spreads_a_stay_over_its_nights():
    df, _ = clean(pd.DataFrame([bookings(is_canceled=1)]))
    n = nightly(df, np.array([0.4]))
    assert len(n) == 2 and n["expected"].tolist() == [0.4, 0.4] and n["actual"].sum() == 2


def test_no_overbooking_changes_nothing_and_more_overbooking_walks_more():
    nights = pd.DataFrame({"booked": [100] * 50, "expected": [30.0] * 50, "actual": [30] * 50, "adr": [100.0] * 50})
    zero = overbooking(nights, "expected", 0)
    assert zero["extra_rooms_sold"] == 0 and zero["net_revenue_eur"] == 0
    assert overbooking(nights, "expected", 1.0)["guests_walked"] > overbooking(nights, "expected", 0.5)["guests_walked"]
