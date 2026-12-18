# Reducing Revenue Loss from Hotel Booking Cancellations

**Question:** about 37% of hotel bookings are cancelled. Which bookings are at risk, how much booking value is involved, and what should the hotel do about it?

## Data
- [Hotel booking demand dataset](https://doi.org/10.1016/j.dib.2018.11.126): 119,390 bookings from two hotels in Portugal, arrivals July 2015 to August 2017.
- Download `hotel_bookings.csv` and place it next to the notebook.
- Added data: Portugal national holidays (`holidays` package).

## What I did
1. **Cleaned the data:** filled missing values, converted dates, removed 827 unusable rows (no guests, no nights, impossible price). Kept 31,926 repeated rows because there is no booking ID to prove they are errors.
2. **SQL analysis:** cancellation rate and booking value at risk by hotel, lead time, market segment, deposit type and month.
3. **Feature engineering:** total guests, weekend arrival, near-holiday flag, guest history, previous cancellation rate, agent and company flags.
4. **Removed leaking columns:** for example the assigned room type, which is often set at check-in.
5. **Compared four models** (Logistic Regression, Decision Tree, Random Forest, XGBoost) using a time-based split: train on earlier bookings, test on later ones.
6. **Grouped bookings into High, Medium and Low risk** so the hotel knows where to act first.

## Key findings
- 16.72 million of 42.71 million booking value (39.2%) belonged to cancelled bookings. This is value at risk, not lost revenue, because rooms can be resold.
- Cancellation rises from 9.7% (booked 0-7 days ahead) to 57.1% (over 180 days ahead).
- Online travel agents carry 61% of value at risk.
- Guests who had cancelled before cancelled again 92% of the time.
- Non-refundable bookings show 99.4% cancellation. This is unexplained and needs checking with the hotel before any policy change.

## Model result
Best model: XGBoost, tested on bookings from May to August 2017.

| Metric | Value |
|---|---|
| ROC-AUC | 0.826 |
| Accuracy | 75.1% |
| Precision | 79.8% |
| Recall | 51.9% |

Always guessing "not cancelled" scores 59% accuracy on the same data.

| Risk level | Share of bookings | Actually cancelled | Share of all cancellations |
|---|---|---|---|
| High | 24% | 82% | 48% |
| Medium | 18% | 50% | 22% |
| Low | 58% | 21% | 30% |

An earlier version of this project reported 84% accuracy. It used columns that are not known at booking time and a random split. Removing them and testing on later months gives the lower, more realistic figure.

## Recommendations
1. Reconfirm High-risk bookings before arrival.
2. Add a check-in step for bookings made more than 90 days ahead.
3. Ask guests who cancelled before for a deposit.
4. Investigate non-refundable group and agent bookings before changing deposit rules.
5. Use expected daily cancellations for cautious overbooking.

Each recommendation should be tested (for example with an A/B trial) before a full rollout.

## Streamlit app
`app.py` is a small web form: enter a booking and see its cancellation risk (High, Medium or Low).

Run it locally:
```
pip install -r requirements.txt
streamlit run app.py
```

## Run the notebook
```
pip install pandas numpy matplotlib scikit-learn xgboost holidays joblib jupyter
```
Put `hotel_bookings.csv` next to `Hotel_Cancellation_Analysis.ipynb` and run all cells.

## Limitations
- Two hotels in Portugal, data from 2015 to 2017.
- No payment, room capacity or cancellation cost data.
- Repeated rows are kept and affect some rates.
- The model relies strongly on deposit type, which behaves unusually.
- Special requests, agent and price may change after booking; confirm timing with the hotel.
- Results show patterns, not proven causes.
