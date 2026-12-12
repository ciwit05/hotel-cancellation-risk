"""Part II modeling: time-based split, four models, leakage tests.
Usage: python model_hotels.py data/clean_hotels.csv out/
"""
import sys, json, os
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, accuracy_score

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
df = pd.read_csv(src, parse_dates=["arrival_date"])
df["raw_dup"] = pd.read_csv(src.replace(".csv", "_dupflag.csv")).raw_dup.values
# country: keep the 15 most common in training years, rest -> Other (avoids ~170 rare levels)
top = df[df.arrival_date_year < 2017].country.value_counts().index[:15]
df["country_grp"] = np.where(df.country.isin(top), df.country, "Other")

CAT_BASE = ["hotel", "meal", "market_segment", "distribution_channel",
            "reserved_room_type", "customer_type"]
NUM_BASE = ["lead_time", "arrival_month_num", "arrival_date_week_number",
            "arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
            "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
            "previous_bookings_not_canceled", "days_in_waiting_list", "adr",
            "total_of_special_requests", "has_agent", "has_company", "total_nights", "has_kids",
            "had_prev_cancel"]
SUSPECT = {  # name -> (cat cols, num cols)
    "parking": ([], ["required_car_parking_spaces"]),
    "deposit": (["deposit_type"], []),
    "country": (["country_grp"], ["is_domestic"]),
    "booking_changes": ([], ["booking_changes"]),
}

def cols(extra=()):
    c, n = list(CAT_BASE), list(NUM_BASE)
    for e in extra:
        c += SUSPECT[e][0]; n += SUSPECT[e][1]
    return c, n

def capture(y, p, frac=0.2):
    k = int(round(len(p) * frac))
    idx = np.argsort(-p)[:k]
    return y[idx].sum() / y.sum()

def models(cat, num):
    ohe = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                             ("n", StandardScaler(), num)])
    ohe_raw = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                                 ("n", "passthrough", num)])
    ordinal = ColumnTransformer([("c", __import__("sklearn.preprocessing", fromlist=["OrdinalEncoder"])
                                  .OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
                                 ("n", "passthrough", num)])
    return {
        "Logistic regression": make_pipeline(ohe, LogisticRegression(max_iter=3000, C=1.0)),
        "Decision tree": make_pipeline(ohe_raw, DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=0)),
        "Random forest": make_pipeline(ohe_raw, RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                       max_features="sqrt", n_jobs=-1, random_state=0)),
        "Gradient boosting": make_pipeline(ordinal, HistGradientBoostingClassifier(
            categorical_features=list(range(len(cat))), learning_rate=0.08, max_iter=400,
            max_leaf_nodes=31, l2_regularization=1.0, random_state=0)),
    }

def evaluate(tr, te, extra=(), which=None):
    cat, num = cols(extra)
    res = {}
    for name, m in models(cat, num).items():
        if which and name not in which: continue
        m.fit(tr[cat + num], tr.is_canceled)
        p = m.predict_proba(te[cat + num])[:, 1]
        y = te.is_canceled.values
        res[name] = dict(auc=roc_auc_score(y, p),
                         acc=accuracy_score(y, p >= .5),
                         precision=precision_score(y, p >= .5),
                         recall=recall_score(y, p >= .5),
                         top20=capture(y, p),
                         model=m, p=p)
    return res

train = df[df.arrival_date_year < 2017].copy()
test = df[df.arrival_date_year == 2017].copy()
print("train", len(train), "test", len(test),
      "test cancel rate", round(test.is_canceled.mean(), 3),
      "-> 'always no' accuracy", round(1 - test.is_canceled.mean(), 3))

# ---- 1. main model: booking-time-safe features only
main = evaluate(train, test)
rows = []
for k, v in main.items():
    rows.append(dict(spec="Main (safe)", model=k, **{m: round(v[m], 3) for m in ["auc", "acc", "precision", "recall", "top20"]}))
    print(f"{k:22s} AUC {v['auc']:.3f} acc {v['acc']:.3f} P {v['precision']:.3f} R {v['recall']:.3f} top20 {v['top20']:.3f}")

# ---- 2. leakage tests: add each suspect back, plus all together (gradient boosting + LR)
for extra in [("parking",), ("deposit",), ("country",), ("booking_changes",),
              ("parking", "deposit", "country", "booking_changes")]:
    r = evaluate(train, test, extra, which=["Logistic regression", "Gradient boosting"])
    label = "+ " + " + ".join(extra) if len(extra) < 4 else "+ all four suspects"
    for k, v in r.items():
        rows.append(dict(spec=label, model=k, **{m: round(v[m], 3) for m in ["auc", "acc", "precision", "recall", "top20"]}))
        print(f"{label:28s} {k:20s} AUC {v['auc']:.3f} top20 {v['top20']:.3f}")

# ---- 3. duplicates: drop raw-identical rows from both train and test
r = evaluate(train[train.raw_dup == 0], test[test.raw_dup == 0],
             which=["Logistic regression", "Gradient boosting"])
for k, v in r.items():
    rows.append(dict(spec="Main, duplicates removed", model=k, **{m: round(v[m], 3) for m in ["auc", "acc", "precision", "recall", "top20"]}))
    print(f"{'no duplicates':28s} {k:20s} AUC {v['auc']:.3f} top20 {v['top20']:.3f}")
# trained without dups, scored on the full 2017 test set
r = evaluate(train[train.raw_dup == 0], test, which=["Gradient boosting"])
for k, v in r.items():
    rows.append(dict(spec="Trained w/o duplicates, full test", model=k, **{m: round(v[m], 3) for m in ["auc", "acc", "precision", "recall", "top20"]}))
    print(f"{'train no dups, full test':28s} {k:20s} AUC {v['auc']:.3f} top20 {v['top20']:.3f}")

pd.DataFrame(rows).to_csv(f"{out}/results.csv", index=False)
best = main["Gradient boosting"]
test["risk"] = best["p"]
test[["hotel", "arrival_date", "lead_time", "market_segment", "adr", "total_nights",
      "is_canceled", "risk", "deposit_type"]].to_csv(f"{out}/test_scores.csv", index=False)
pd.to_pickle({"main": {k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in main.items()},
              "gb_model": best["model"], "lr_model": main["Logistic regression"]["model"]},
             f"{out}/main.pkl")
