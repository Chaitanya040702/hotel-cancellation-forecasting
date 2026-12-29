# Case study: how many extra rooms should a hotel sell to cover cancellations?

**Revenue management · Hotels**

> Practice project on a public dataset of real hotel bookings. Not client work.

## The answer

**Sell up to 3 extra rooms, and only on nights that are nearly full. For these two hotels that was worth about €28,800 in 7.5 months, not millions.**

- **Cancellations look worse than they are.** Guests cancelled 39% of 2017 bookings, worth €7.2 million at the booked prices. Most of those rooms were sold again.
- **Only nearly full nights matter.** There were 85 across both hotels, with 437 empty rooms between them.
- **A simple rule is enough.** The prediction model did no better at this decision.

## The business question

Sell too few rooms and some sit empty. Sell too many and a guest arrives to no room. Where is the balance? I broke that into three questions:

1. How much do cancellations really cost?
2. Can we predict who will cancel?
3. How many extra rooms are worth the risk?

## What I found

### 1. The €7.2 million is not the real loss

96% of the City Hotel's cancellations came more than a week ahead, in time to sell the room again.

| 15 Jan to 31 Aug 2017 | City Hotel | Resort Hotel |
|---|---|---|
| Rooms (most ever occupied on one night before 2017) | 226 | 187 |
| Room-nights cancelled | 36,055 | 20,367 |
| Cancelled in the last week | 1,519 | 878 |
| Rooms left empty, for any reason | 5,734 | 5,620 |
| Nights at least 95% booked a week ahead | 60 of 229 | 25 of 229 |
| **Rooms left empty on those nights** | **332** | **105** |

Overselling can only help with the last row. On other nights the hotel still had rooms to sell.

### 2. Cancellations can be predicted, but not the late ones

Tested on 40,509 bookings from 2017 that it never saw, the model ranks bookings by risk far better than segment averages (AUC 0.83 against 0.71, where 0.5 is a coin toss and 1 is perfect). It is weak at saying which will cancel in the last week (0.64), and it forecast about twice as many as happened. Those late cancellations are the ones that matter here.

![Weekly forecast against actual cancellations](images/weekly_forecast.png)

Guests who make a special request cancel half as often (22% against 48%).

### 3. Three extra rooms is the best balance

| Both hotels, 85 nearly full nights in 2017 | Empty rooms filled | Guests turned away | Net gain |
|---|---|---|---|
| 2 extra rooms a night | 150 | 1 | €20,600 |
| **3 extra rooms a night (my pick)** | **219** | **7** | **€28,800** |
| 5 extra rooms a night | 311 | 67 | €27,200 |
| Model, covering 25% of its forecast | 166 | 11 | €18,600 |
| Model, covering 50% of its forecast | 287 | 116 | €15,100 |

**Why 3?** Tested on 2016, 5 extra rooms earned the most money, so a rule based on profit alone would have picked 5. In 2017 that turned away 67 guests and earned slightly less than 3 did. Selling 3 turned away few guests in both years (14 in 2016, 7 in 2017).

Every setting for both hotels: [`results/overbooking_policies.csv`](results/overbooking_policies.csv).

## What I recommend

1. Don't plan around the €7.2 million. Most cancelled rooms were sold again.
2. On nights at least 95% booked a week ahead, sell up to 3 extra rooms. Review guests turned away every month.
3. Invite special requests at booking. Guests who make one are much more likely to turn up.
4. Recalibrate the model every quarter, because cancellation rates move.
5. Check how "non-refundable" deposits are recorded before relying on them.

## Risks

| Risk | What it could change | How to check |
|---|---|---|
| I chose 3 after seeing both years | The gain could be smaller | Try it on new nights before relying on it |
| The data has no room counts or costs | The money figures are estimates | Use the hotel's own numbers |
| The probabilities run a little low for 2017. Bookings given about a 25% chance cancelled 36% of the time | The model would underestimate cancellations | Recalibrate every few months |
| Special requests can be added after booking, and the data doesn't say when | Without that column the model scores 0.81 instead of 0.83 | Record when each request is made |
| Two hotels in one country, 2015 to 2017 | Patterns will differ elsewhere and after COVID | Test on the hotel's own bookings |

**Assumptions to check with a real hotel:**

- The data has no room counts. I used the most rooms ever occupied on one night. Bookings on the books almost never went above that number, which suggests it is close.
- There are enough extra guests to sell to on nearly full nights, each staying one night at that night's average price.
- Extra guests show up as often as guests who booked in the last week did before 2017 (87% at the City Hotel, 94% at the Resort Hotel).
- A guest turned away costs 1.5 nights' price to relocate. Reputation costs more.

**Correction, December 2026:** an earlier version said the City Hotel could fill about 25,800 empty room-nights. That was wrong. It counted every cancelled booking as an empty room, even when the room had been sold again.

## How I did it

### The data, and the traps in it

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
- About 32,000 rows are exact copies of others. With no booking ID, they can't be told apart from genuine group bookings, so they're kept. Splitting by arrival date keeps copies of the same group on the same side of the test. They do make the scores look better: counting each distinct booking once, the model's AUC is 0.76 instead of 0.83, and the segment average's is 0.64 instead of 0.71. The model's lead stays about the same.

The country column is left out because of how it's recorded, though a guest's origin could genuinely matter.

### How the model was tested

- **Trained on arrivals up to December 2016, tested on January to August 2017.** That's how it would be used: learn from the past, predict the future. A random split would let the model see the same group bookings on both sides.
- **Three methods compared:** past cancellation rate for the booking's segment and deposit type (what a manager can do today), logistic regression and gradient boosting.

| Method | AUC | Brier score (lower is better) |
|---|---|---|
| Segment average (no model) | 0.707 | 0.188 |
| Logistic regression | 0.806 | 0.166 |
| **Gradient boosting** | **0.828** | **0.163** |

**What drives the prediction:** deposit type, lead time, special requests, market segment and customer type. Guests who make a special request cancel half as often (22% against 48%).

![What drives the prediction](images/drivers.png)

**The probabilities run a little low for 2017.** More guests cancelled than in earlier years (38.8%), so bookings given about a 25% chance cancelled 36% of the time. A hotel using this should recalibrate every few months.

![Calibration](images/calibration.png)

**Added up by night, the model is off by 12.8%**, against 18.8% for segment averages. This checks the probabilities. It isn't a forecast a hotel could make in advance, because it counts every booking ever made for that night, including last-minute ones.

### How the overselling was tested

The decision is made one week before each night, using only the bookings the hotel had by then. The simulation adds extra rooms on top of the bookings each hotel really took, and an extra guest can only fill a room that was really empty.

## Run it

```bash
pip install -r requirements.txt
python src/run.py    # downloads the data, about 40 seconds
pytest
```

| Path | What it does |
|---|---|
| [`src/prepare.py`](src/prepare.py) | Cleaning, the leakage list and the time split |
| [`src/model.py`](src/model.py) | The three methods and their scores |
| [`src/decide.py`](src/decide.py) | What was on the books a week ahead, and the overbooking simulation |
| [`src/run.py`](src/run.py) | Runs everything and draws the charts |
| [`results/`](results) | Scores, drivers, nightly forecasts and policy results |

**Tools:** Python, pandas, scikit-learn, simulation

## Data

Antonio, N., Almeida, A. and Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. CC BY 4.0. Copy from [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11), the same file as the Kaggle "Hotel booking demand" dataset.
