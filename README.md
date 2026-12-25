# Hotel cancellations: who will cancel, and how many rooms to resell

Two hotels lost 39% of their 2017 bookings to cancellations: €7.2 million of room revenue. This project predicts cancellations at the moment a booking arrives, forecasts cancelled room-nights for each night, and tests how many extra rooms the hotels could safely sell.

**Built with:** Python · pandas · scikit-learn · simulation

> Practice project on a public dataset of real hotel bookings. Not client work.

## Summary for a revenue manager

- **A model ranks bookings by risk far better than segment averages** (AUC 0.83 against 0.71) when tested on 40,509 bookings from 2017 that it never saw.
- **Nightly cancellation forecasts are off by 12.8%**, against 18.8% for the segment averages most hotels use.
- **Reselling 75% of the forecast cancellations is the sweet spot.** In the simulation, the City Hotel fills about 25,800 empty room-nights in 7.5 months and turns away about 7 guests in total. Reselling 100% oversells on 36% of nights.
- **The model beats segment averages on both hotels.** At the 75% setting the Resort Hotel fills 1,300 more room-nights than with segment averages and turns away 28 fewer guests.

![Weekly forecast against actual cancellations](images/weekly_forecast.png)

## The data, and the traps in it

119,390 bookings for a city hotel and a resort hotel in Portugal, July 2015 to August 2017 ([Antonio, Almeida and Nunes, 2019](https://doi.org/10.1016/j.dib.2018.11.126)). Prices are taken to be in euros: the data doesn't name a currency, but both hotels are in Portugal.

**Seven columns would leak the answer.** They are only filled in after the guest cancels or arrives, so a model trained on them can't be used on the day a booking comes in:

| Column | Why it can't be used |
|---|---|
| reservation_status, reservation_status_date | They are the outcome |
| assigned_room_type | Set at check-in |
| country | Confirmed at check-in. Cancelled bookings keep a default, so "Portugal" marks many of them (57% cancel, against 20% for Britain) |
| booking_changes, days_in_waiting_list | Keep counting after the booking is made |
| required_car_parking_spaces | Not one of the 7,400 bookings with a parking request was cancelled, so it's recorded at arrival |

With these columns the model scores 0.876 instead of 0.828. It looks better, but it would fail in use.

![Leaking columns inflate the score](images/model_comparison.png)

**Other problems found:**

- 827 bookings had no guests, no nights or an impossible price (one at €5,400 a night). All removed and counted in [`results/cleaning_log.csv`](results/cleaning_log.csv).
- 99% of "non-refundable" deposits are cancelled, the opposite of what the name suggests. The model uses the column as it is, but a hotel should check how it records deposits before trusting it.
- About 32,000 rows are exact copies of others. With no booking ID, they can't be told apart from genuine group bookings, so they're kept. Splitting by arrival date keeps copies of the same group on the same side of the test.

## How the model was tested

- **Trained on arrivals up to December 2016, tested on January to August 2017.** That's how it would be used: learn from the past, predict the future. A random split would let the model see the same group bookings on both sides.
- **Three methods compared:** past cancellation rate for the booking's segment and deposit type (what a manager can do today), logistic regression and gradient boosting.

| Method | AUC | Brier score (lower is better) |
|---|---|---|
| Segment average (no model) | 0.707 | 0.188 |
| Logistic regression | 0.806 | 0.166 |
| **Gradient boosting** | **0.828** | **0.163** |

**What drives the prediction:** deposit type, lead time, special requests, market segment and customer type. Guests who make a special request cancel half as often (22% against 48%).

![What drives the prediction](images/drivers.png)

**The probabilities run a little low for 2017.** More guests cancelled than in earlier years (38.8%), so bookings given about a 25% chance cancelled 36% of the time. The nightly forecasts are still close, but a hotel using this should recalibrate every few months.

![Calibration](images/calibration.png)

## How many extra rooms to sell

Each night, the hotel can sell extra rooms to cover the cancellations it expects. Sell too few and rooms sit empty; sell too many and a guest arrives to no room.

The simulation sells extra rooms to cover 50%, 75% or 100% of the forecast, and draws at random 200 times whether each extra guest shows up.

| City Hotel, Jan to Aug 2017 | Extra rooms sold | Empty room-nights filled | Guests turned away | Nights oversold |
|---|---|---|---|---|
| Resell 50% (model) | 31,116 | 17,209 | 0 | 0% |
| **Resell 75% (model)** | **46,723** | **25,821** | **7** | **0.5%** |
| Resell 75% (segment average) | 43,724 | 24,200 | 3 | 0.4% |
| Resell 100% (model) | 62,339 | 33,637 | 834 | 36% |

All policies for both hotels: [`results/overbooking_policies.csv`](results/overbooking_policies.csv).

**Assumptions to check with a real hotel:**

- The hotel is full at the rooms it booked. The data has no room counts, so the revenue figures are an upper bound and are best used to compare policies.
- A guest turned away costs 1.5 nights' price to relocate. Reputation costs more, which is another reason to stop at 75%.
- Extra guests show up at that night's average predicted rate.

## Recommendations

1. Forecast cancellations per night with the model instead of segment averages.
2. Resell up to 75% of the forecast cancellations, and review walked guests every month.
3. Invite special requests at booking. Guests who make one are much more likely to turn up.
4. Recalibrate the model every quarter, because cancellation rates move.
5. Check how "non-refundable" deposits are recorded before relying on them.

## Limits

- Two hotels in one country, 2015 to 2017. Patterns will differ elsewhere and after COVID.
- No room counts or costs, so the money figures are a comparison, not a forecast.
- The country column is left out because of how it's recorded, though a guest's origin could genuinely matter.

## Run it

```bash
pip install -r requirements.txt
python src/run.py    # downloads the data, about 30 seconds
pytest
```

| Path | What it does |
|---|---|
| [`src/prepare.py`](src/prepare.py) | Cleaning, the leakage list and the time split |
| [`src/model.py`](src/model.py) | The three methods and their scores |
| [`src/decide.py`](src/decide.py) | Nightly forecasts and the overbooking simulation |
| [`src/run.py`](src/run.py) | Runs everything and draws the charts |
| [`results/`](results) | Scores, drivers, nightly forecasts and policy results |

## Data

Antonio, N., Almeida, A. and Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. CC BY 4.0. Copy from [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11), the same file as the Kaggle "Hotel booking demand" dataset.
