"""Train and test the cancellation models."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from prepare import CATEGORICAL, LEAKS, NUMERIC


def logistic():
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL)])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5))


def boosted(features=NUMERIC + CATEGORICAL):
    cats = [c for c in features if c not in NUMERIC]
    pre = ColumnTransformer([("num", "passthrough", [c for c in features if c in NUMERIC]),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats)])
    model = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=400, max_leaf_nodes=31, l2_regularization=1.0,
                                           categorical_features=list(range(len(features) - len(cats), len(features))),
                                           random_state=0)
    return make_pipeline(pre, model)


def segment_rate(train, test):
    """Baseline a manager could use without any model: past cancellation rate of the booking's segment and deposit type."""
    keys = ["hotel", "market_segment", "deposit_type"]
    rate = train.groupby(keys)["is_canceled"].mean().rename("p")
    p = test.join(rate, on=keys)["p"].fillna(train["is_canceled"].mean())
    return p.to_numpy()


def scores(y, p):
    return {"auc": round(roc_auc_score(y, p), 3), "brier": round(brier_score_loss(y, p), 4)}


def leaky_features():
    """The honest features plus the leaking columns, to show how misleading they are."""
    return NUMERIC + CATEGORICAL + ["booking_changes", "days_in_waiting_list", "country", "assigned_room_type",
                                    "required_car_parking_spaces"]


def fit_leaky(train, test):
    feats = leaky_features()
    m = boosted(feats)
    X = lambda d: d.assign(country=d["country"].fillna("unknown"))[feats]
    m.fit(X(train), train["is_canceled"])
    return m.predict_proba(X(test))[:, 1]
