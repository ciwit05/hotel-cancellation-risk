import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
import sys; sys.argv=["x","data/clean_hotels.csv","out"]
d = pd.read_csv("data/clean_hotels.csv")
tr, te = d[d.arrival_date_year<2017], d[d.arrival_date_year==2017]
# --- interpretable LR in natural units
def X(df):
    o = pd.DataFrame(index=df.index)
    o["Lead time (+30 days)"] = df.lead_time/30
    o["Previous cancellation"] = df.had_prev_cancel
    o["City hotel (vs resort)"] = (df.hotel=="City Hotel").astype(int)
    o["Groups segment"] = (df.market_segment=="Groups").astype(int)
    o["Online travel agent segment"] = (df.market_segment=="Online TA").astype(int)
    o["Transient customer"] = (df.customer_type=="Transient").astype(int)
    o["Booked via agent"] = df.has_agent
    o["Rate (+EUR 10/night)"] = df.adr/10
    o["Each special request"] = df.total_of_special_requests
    o["Repeat guest"] = df.is_repeated_guest
    o["Stay length (+1 night)"] = df.total_nights
    o["Has kids"] = df.has_kids
    o["Weekend nights share"] = np.where(df.total_nights>0, df.stays_in_weekend_nights/df.total_nights.clip(lower=1),0)
    o["Waiting list (+10 days)"] = df.days_in_waiting_list/10
    o["Prior non-canceled stays"] = df.previous_bookings_not_canceled.clip(upper=10)
    return o
lr = LogisticRegression(C=100, max_iter=5000).fit(X(tr), tr.is_canceled)
from sklearn.metrics import roc_auc_score
print("interpretable LR test AUC", round(roc_auc_score(te.is_canceled, lr.predict_proba(X(te))[:,1]),3))
orr = pd.Series(np.exp(lr.coef_[0]), X(tr).columns).sort_values(ascending=False)
print(orr.round(2).to_string()); orr.round(3).to_csv("out/odds_ratios.csv")
# --- permutation importance for the gradient boosting model
pk = pd.read_pickle("out/main.pkl"); gb = pk["gb_model"]
cols = list(gb[0].transformers_[0][2]) + list(gb[0].transformers_[1][2])
pi = permutation_importance(gb, te[cols], te.is_canceled, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)
imp = pd.Series(pi.importances_mean, cols).sort_values(ascending=False)
print(imp.head(10).round(4).to_string()); imp.round(4).to_csv("out/gb_importance.csv")
# --- business scenario on 2017 test scores
s = pd.read_csv("out/test_scores.csv")
s["decile"] = pd.qcut(s.risk.rank(method="first", ascending=False), 10, labels=range(1,11))
dec = s.groupby("decile").agg(bookings=("risk","size"), avg_risk=("risk","mean"), actual=("is_canceled","mean"))
print(dec.round(3).to_string()); dec.round(3).to_csv("out/deciles.csv")
s["nights_value"]=s.adr*s.total_nights
top = s.risk >= s.risk.quantile(0.8)
print("top20 cancel rate", s[top].is_canceled.mean().round(3), "rest", s[~top].is_canceled.mean().round(3))
print("canceled revenue in top20 share", (s[top&(s.is_canceled==1)].nights_value.sum()/s[s.is_canceled==1].nights_value.sum()).round(3))
# risk bands
bands = pd.cut(s.risk,[0,.3,.6,1],labels=["Low (<30%)","Medium (30-60%)","High (>60%)"])
print(s.groupby(bands).agg(n=("risk","size"),actual=("is_canceled","mean")).assign(share=lambda x:x.n/x.n.sum()).round(3))
# calibration check
print("mean predicted", s.risk.mean().round(3), "actual", s.is_canceled.mean().round(3))
