"""Hotel Booking Cancellation Risk: Streamlit app (QM 389, Part II).

Trains a gradient boosting model on 2015-16 arrivals, tests it on 2017 arrivals,
and lets a revenue manager score a new booking or review a whole arrivals list.
Only information known at booking time is used.
"""
from datetime import date, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

st.set_page_config(page_title="Booking Cancellation Risk", page_icon="🏨", layout="wide")

OCEAN, SAND, TERRA, SEA = "#2f6f8f", "#e2a868", "#b04a33", "#3f7f6a"
TEAL, AMBER = OCEAN, SAND  # chart colours used below
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700&display=swap');
body, p, label, li, td, th, input, textarea, button p, summary p {{ font-family: 'Nunito', sans-serif; }}
h1, h2, h3, h4 {{ color: {OCEAN}; font-family: 'Nunito', sans-serif !important; font-weight: 700 !important; }}
div[data-testid="stMetricValue"] {{ color: {TERRA}; font-weight: 700; }}
.band {{ padding: 0.9rem 1.2rem; border-radius: 18px; font-size: 1.05rem; }}
.hero {{ background: {OCEAN}; color: #fdf8ef; padding: 1.4rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem; }}
.hero h1 {{ color: #fdf8ef !important; margin: 0; font-size: 2.2rem; }}
.hero p {{ color: #d7ecf3; margin: 0.3rem 0 0; }}
button[data-baseweb="tab"] p {{ font-weight: 600; }}
</style>""", unsafe_allow_html=True)

DATA = "clean_hotels.csv"
CAT = ["hotel", "meal", "market_segment", "distribution_channel",
       "reserved_room_type", "customer_type"]
NUM = ["lead_time", "arrival_month_num", "arrival_date_week_number",
       "arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
       "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
       "previous_bookings_not_canceled", "days_in_waiting_list", "adr",
       "total_of_special_requests", "has_agent", "has_company", "total_nights", "has_kids",
       "had_prev_cancel"]
FEATURES = CAT + NUM
HIGH, LOW = 0.60, 0.30  # risk-band cut-offs


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Training the model on 2015–16 bookings (about 10 seconds)…")
def load_and_train():
    df = pd.read_csv(DATA, parse_dates=["arrival_date"])
    train = df[df.arrival_date_year < 2017]
    test = df[df.arrival_date_year == 2017].copy()
    model = make_pipeline(
        ColumnTransformer([
            ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
            ("n", "passthrough", NUM)]),
        HistGradientBoostingClassifier(categorical_features=list(range(len(CAT))),
                                       learning_rate=0.08, max_iter=400, max_leaf_nodes=31,
                                       l2_regularization=1.0, random_state=0))
    model.fit(train[FEATURES], train.is_canceled)
    test["risk"] = model.predict_proba(test[FEATURES])[:, 1]
    options = {c: sorted(df[c].unique()) for c in CAT}
    return model, test, options, train.is_canceled.mean()


def band(p):
    """Returns band name, background colour, text colour and the recommended action."""
    if p >= HIGH:
        return "High", TERRA, "#fff7ef", "Ask for a deposit or prepayment, and count it in the overbooking buffer."
    if p >= LOW:
        return "Medium", SAND, "#3d2a10", "Send a confirmation reminder 7–14 days before arrival."
    return "Low", SEA, "#f2fbf7", "No action needed. Treat it as a firm booking."


def build_row(inp):
    arr = inp["arrival"]
    r = dict(inp)
    r.pop("arrival")
    r.update(
        lead_time=(arr - inp["booked_on"]).days,
        arrival_month_num=arr.month,
        arrival_date_week_number=arr.isocalendar()[1],
        arrival_date_day_of_month=arr.day,
        total_nights=inp["stays_in_weekend_nights"] + inp["stays_in_week_nights"],
        has_kids=int(inp["children"] + inp["babies"] > 0),
        had_prev_cancel=int(inp["previous_cancellations"] > 0),
    )
    r.pop("booked_on")
    return pd.DataFrame([r])[FEATURES]


model, test, options, base_rate = load_and_train()

# ---------------------------------------------------------------- header
st.markdown('<div class="hero"><h1>Front Desk · Booking Cancellation Risk</h1>'
            "<p>For hotel revenue managers: score each booking's chance of cancelling, so deposits and "
            "overbooking are based on the booking itself rather than on averages. Trained on 2015–16 "
            "arrivals at a Lisbon city hotel and an Algarve resort, tested on 2017.</p></div>",
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["① Score a booking", "② Review an arrivals list", "③ How reliable is it?"])

# ---------------------------------------------------------------- tab 1
with tab1:
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Booking details")
        c1, c2 = st.columns(2)
        hotel = c1.selectbox("Hotel", options["hotel"])
        segment = c2.selectbox("Market segment", options["market_segment"],
                               index=options["market_segment"].index("Online TA"))
        booked_on = c1.date_input("Booked on", date(2017, 3, 1))
        arrival = c2.date_input("Arrival date", date(2017, 7, 15))
        wk = c1.number_input("Weekend nights", 0, 20, 2)
        wd = c2.number_input("Weekday nights", 0, 50, 3)
        adults = c1.number_input("Adults", 1, 4, 2)
        children = c2.number_input("Children", 0, 3, 0)
        adr = c1.number_input("Nightly rate (€)", 0.0, 510.0, 110.0, step=5.0)
        requests = c2.number_input("Special requests (e.g. high floor, cot)", 0, 5, 0)
        with st.expander("More details (defaults are the most common values)"):
            d1, d2 = st.columns(2)
            customer = d1.selectbox("Customer type", options["customer_type"],
                                    index=options["customer_type"].index("Transient"))
            channel = d2.selectbox("Distribution channel", options["distribution_channel"],
                                   index=options["distribution_channel"].index("TA/TO"))
            meal = d1.selectbox("Meal plan", options["meal"], index=options["meal"].index("BB"))
            room = d2.selectbox("Room type booked", options["reserved_room_type"])
            babies = d1.number_input("Babies", 0, 2, 0)
            waiting = d2.number_input("Days on waiting list", 0, 400, 0)
            repeat = d1.checkbox("Repeat guest")
            has_agent = d2.checkbox("Booked through a travel agent", value=True)
            has_company = d1.checkbox("Company account")
            prev_c = d2.number_input("Guest's previous cancellations", 0, 30, 0)
            prev_ok = d1.number_input("Guest's previous completed stays", 0, 30, 0)

    if arrival < booked_on:
        right.error("The arrival date is before the booking date.")
        st.stop()

    inp = dict(hotel=hotel, meal=meal, market_segment=segment, distribution_channel=channel,
               reserved_room_type=room, customer_type=customer, arrival=arrival, booked_on=booked_on,
               stays_in_weekend_nights=wk, stays_in_week_nights=wd, adults=adults,
               children=children, babies=babies, is_repeated_guest=int(repeat),
               previous_cancellations=prev_c, previous_bookings_not_canceled=prev_ok,
               days_in_waiting_list=waiting, adr=adr, total_of_special_requests=requests,
               has_agent=int(has_agent), has_company=int(has_company))
    p = model.predict_proba(build_row(inp))[0, 1]
    name, colour, ink, action = band(p)
    pct_rank = (test.risk < p).mean()

    with right:
        st.subheader("Cancellation risk")
        m1, m2 = st.columns(2)
        m1.metric("Chance this booking cancels", f"{p:.0%}",
                  f"{(p - base_rate) * 100:+.0f} pts vs. average of {base_rate:.0%}", delta_color="inverse")
        m2.metric("Riskier than", f"{pct_rank:.0%}", "of 2017 bookings", delta_color="off")
        st.markdown(f'<div class="band" style="background:{colour};color:{ink}"><b>{name} risk.</b> {action}</div>',
                    unsafe_allow_html=True)

        st.markdown("#### What would change the risk?")
        st.caption("The same booking with one detail changed:")
        levers = []
        def what_if(label, **changes):
            alt_inp = {**inp, **changes}
            q = model.predict_proba(build_row(alt_inp))[0, 1]
            levers.append((label, q))
        lead = (arrival - booked_on).days
        if lead > 14:
            what_if("Booked 14 days before arrival", booked_on=arrival - timedelta(days=14))
        if lead < 180:
            what_if("Booked 6 months before arrival", booked_on=arrival - timedelta(days=180))
        if requests == 0:
            what_if("Guest made 1 special request", total_of_special_requests=1)
        other = "Resort Hotel" if hotel == "City Hotel" else "City Hotel"
        what_if(f"Same booking at the {other}", hotel=other)
        what_if("Direct booking (no agent)", market_segment="Direct", distribution_channel="Direct", has_agent=0)
        if not repeat:
            what_if("Guest is a repeat customer", is_repeated_guest=1, previous_bookings_not_canceled=max(prev_ok, 1))
        lv = pd.DataFrame(levers, columns=["Change", "Risk"])
        lv["Difference"] = lv.Risk - p
        chart = alt.Chart(lv).mark_bar(cornerRadiusEnd=6).encode(
            x=alt.X("Difference:Q", title="Change in risk (percentage points)",
                    axis=alt.Axis(format="+.0%")),
            y=alt.Y("Change:N", sort="x", title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.condition("datum.Difference > 0", alt.value(TERRA), alt.value(OCEAN)),
            tooltip=[alt.Tooltip("Change"), alt.Tooltip("Risk", format=".0%", title="New risk")],
        ).properties(height=230)
        st.altair_chart(chart, width="stretch")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Which upcoming arrivals need attention?")
    st.caption("Demo uses real 2017 arrivals that the model never saw during training. "
               "Pick a hotel and a week, then decide how many bookings you can review.")
    c1, c2, c3 = st.columns([1, 1, 1.3])
    h = c1.selectbox("Hotel ", ["Both"] + options["hotel"])
    weeks = sorted(test.arrival_date.dt.to_period("W-SUN").unique())
    wk_label = {str(w.start_time.date()): w for w in weeks}
    default = list(wk_label).index("2017-07-10") if "2017-07-10" in wk_label else 0
    w = wk_label[c2.selectbox("Week starting", list(wk_label), index=default)]
    share = c3.slider("Share of bookings your team can review", 5, 50, 20, step=5, format="%d%%") / 100

    sub = test[test.arrival_date.dt.to_period("W-SUN") == w]
    if h != "Both":
        sub = sub[sub.hotel == h]
    sub = sub.sort_values("risk", ascending=False).reset_index(drop=True)
    k = max(1, int(round(len(sub) * share)))
    flagged = sub.head(k)
    caught = flagged.is_canceled.sum() / max(1, sub.is_canceled.sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Bookings arriving", f"{len(sub):,}")
    m2.metric("Expected cancellations (model)", f"{sub.risk.sum():,.0f}",
              help="Sum of every booking's risk. Use it to size the overbooking buffer.")
    m3.metric("Expected cancellations (average rate)", f"{len(sub) * base_rate:,.0f}",
              help="What today's rule-of-thumb gives: bookings × historical average rate.")
    m4.metric("Actually cancelled", f"{sub.is_canceled.sum():,}")
    st.caption("Any single week can go either way. Across all 72 hotel-weeks of 2017, the model's estimate "
               "was off by 38% less than the average-rate rule (see tab ③).")
    st.success(f"Reviewing the riskiest **{share:.0%}** ({k} bookings) would have reached "
               f"**{caught:.0%}** of this week's cancellations. Random review would reach about {share:.0%}.")

    show = flagged[["hotel", "arrival_date", "lead_time", "market_segment", "customer_type",
                    "total_nights", "adr", "total_of_special_requests", "risk", "is_canceled"]].copy()
    show["arrival_date"] = show.arrival_date.dt.date
    show["Action"] = show.risk.map(lambda x: band(x)[0])
    show.columns = ["Hotel", "Arrival", "Lead time (days)", "Segment", "Customer type", "Nights",
                    "Rate €", "Requests", "Risk", "Actually cancelled", "Band"]
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"Risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                "Actually cancelled": st.column_config.CheckboxColumn()})

# ---------------------------------------------------------------- tab 3
with tab3:
    y, pr = test.is_canceled.values, test.risk.values
    auc = roc_auc_score(y, pr)
    order = np.argsort(-pr)
    cum = np.cumsum(y[order]) / y.sum()
    top20 = cum[int(len(y) * 0.2) - 1]
    m1, m2, m3 = st.columns(3)
    m1.metric("RQ1 · Ranking quality (AUC), 2017", f"{auc:.3f}", "target ≥ 0.80", delta_color="off")
    m2.metric("RQ3 · Cancellations caught in riskiest 20%", f"{top20:.0%}", "target ≥ 40%, random = 20%",
              delta_color="off")
    m3.metric("Accuracy vs. always guessing 'no'", f"{((pr >= .5) == y).mean():.0%}",
              f"baseline {1 - y.mean():.0%}", delta_color="off")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Share of cancellations caught as you review more bookings")
        xs = np.linspace(0, 1, 101)
        curve = pd.DataFrame({"Reviewed": xs,
                              "Model": np.interp(xs, np.arange(1, len(y) + 1) / len(y), cum),
                              "Random": xs}).melt("Reviewed", var_name="Method", value_name="Caught")
        st.altair_chart(alt.Chart(curve).mark_line(strokeWidth=3).encode(
            x=alt.X("Reviewed:Q", axis=alt.Axis(format="%"), title="Share of bookings reviewed (riskiest first)"),
            y=alt.Y("Caught:Q", axis=alt.Axis(format="%"), title="Share of cancellations caught"),
            color=alt.Color("Method:N", scale=alt.Scale(range=[TEAL, "#b9b9b9"]))).properties(height=300),
            width="stretch")
    with c2:
        st.markdown("#### Predicted vs. actual cancellation rate, by risk group")
        test["Risk group"] = pd.qcut(test.risk.rank(method="first", ascending=False), 10,
                                     labels=[f"{i}" for i in range(1, 11)])
        dec = test.groupby("Risk group", observed=True).agg(Predicted=("risk", "mean"),
                                                             Actual=("is_canceled", "mean")).reset_index()
        st.altair_chart(alt.Chart(dec.melt("Risk group", var_name="Measure", value_name="Rate")).mark_bar().encode(
            x=alt.X("Risk group:N", title="Risk group (1 = riskiest 10%)", sort=None),
            xOffset="Measure:N",
            y=alt.Y("Rate:Q", axis=alt.Axis(format="%"), title="Cancellation rate"),
            color=alt.Color("Measure:N", scale=alt.Scale(range=[AMBER, TEAL]))).properties(height=300),
            width="stretch")

    st.markdown("""
#### What drives cancellation risk (RQ2)
| Characteristic | Effect on the odds of cancelling* |
|---|---|
| **Long lead time** | ×1.17 for every extra 30 days, about ×2.6 for a booking made 6 months ahead |
| **Transient (individual) customer** vs. contract or group | ×4.4 |
| **Groups segment** | ×3.6 |
| **Online travel agent segment** | ×1.9 |
| **City hotel** vs. resort | ×1.7 |
| *Lowers risk:* each special request ×0.40 · repeat guest ×0.23 | |

*Odds ratios from an explainable logistic regression, with all other characteristics held constant.
The gradient boosting model ranks special requests, lead time, customer type and segment as its most important inputs.

#### Overbooking: forecasting weekly cancellations
Across 72 hotel-weeks in 2017, adding up each booking's risk missed the actual number of cancellations by
**26 a week on average**, compared with **42** for the current rule (bookings × average rate). That's about **38% less error**.
The model runs slightly low in 2017. Scaling it by the last four weeks' actual-to-predicted ratio cuts the error to 21.

#### Honest limits
- **Booking-time data only.** Parking requests, deposit type, guest country and later booking changes all raise accuracy
  (AUC up to 0.86), but they are recorded or updated after the booking is made, so they're left out.
- **Repeated identical rows** (likely rooms in group bookings) make the model look better than it is. Without them, AUC is 0.77.
- **2017 cancelled more than 2015–16** (39% vs. 37%), so the model slightly under-predicts. Retrain it each season.
- The guest's previous-cancellation history behaved very differently in 2017 than in earlier years. Treat it with caution.
""")
    st.caption("Data: Antonio, de Almeida & Nunes (2019), Hotel booking demand datasets, Data in Brief 22, 41–49.")
