"""Rebuild of the Part I cleaning (decisions from the handoff table).
Usage: python clean_hotels.py data/hotels.csv data/clean_hotels.csv
"""
import sys
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, keep_default_na=False, na_values=["NA", ""])
log = []

def drop(mask, why):
    global df
    log.append((why, int(mask.sum())))
    df = df[~mask].copy()

drop((df.adults + df.children.fillna(0) + df.babies) == 0, "zero guests")
drop((df.adr < 0) | (df.adr > 5000), "negative / 5,400 rate")
drop(df.adults > 4, "more than 4 adults")
drop((df.market_segment == "Undefined") | (df.distribution_channel == "Undefined"), "undefined segment/channel")

raw_dup = df.duplicated(keep="first")  # identical on all 32 original columns
print("raw-identical rows kept:", int(raw_dup.sum()))
df["children"] = df.children.fillna(0).astype(int)
df.loc[df.country == "NULL", "country"] = "Unknown"
df["has_agent"] = (df.agent != "NULL").astype(int)
df["has_company"] = (df.company != "NULL").astype(int)
df.loc[df.meal == "Undefined", "meal"] = "SC"
df = df.drop(columns=["agent", "company",
                      "reservation_status", "reservation_status_date", "assigned_room_type"])

months = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
df["arrival_month_num"] = df.arrival_date_month.map({m: i + 1 for i, m in enumerate(months)})
df["arrival_date"] = pd.to_datetime(dict(year=df.arrival_date_year,
                                         month=df.arrival_month_num,
                                         day=df.arrival_date_day_of_month))
df["total_nights"] = df.stays_in_weekend_nights + df.stays_in_week_nights
df["total_guests"] = df.adults + df.children + df.babies
df["has_kids"] = ((df.children + df.babies) > 0).astype(int)
df["had_prev_cancel"] = (df.previous_cancellations > 0).astype(int)
df["is_domestic"] = (df.country == "PRT").astype(int)
import numpy as np
df["log_lead_time"] = np.log1p(df.lead_time)

for why, n in log:
    print(f"dropped {n:>4}  {why}")
print("shape", df.shape, "cancel rate", round(df.is_canceled.mean(), 3))
df.to_csv(dst, index=False)
raw_dup.rename("raw_dup").astype(int).to_csv(dst.replace(".csv","_dupflag.csv"), index=False)
