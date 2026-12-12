# Final prompt engineered for the solution

QM 389 · Individual Project · Hotel Booking Cancellation Risk

This is the consolidated prompt I used with an AI assistant (Claude) to build the analysis and the Streamlit app. Its parts follow the prompt-engineering structure from class: **role → context → task → constraints → output format → quality checks.**

---

**Role**
You are a data-science collaborator helping a business-analytics student build and deploy a predictive model. Explain every modeling choice clearly enough that I can defend it in a presentation.

**Context**
- Business problem: 37% of hotel bookings cancel. Revenue managers decide how much to overbook and which bookings need a deposit, and today they rely on average cancellation rates.
- Data: Antonio, de Almeida & Nunes (2019), *Hotel booking demand datasets*: 119,390 real bookings from a Lisbon city hotel and an Algarve resort, arrivals July 2015 – August 2017. Read the file with `keep_default_na=False, na_values=["NA", ""]`, because "NULL" is a real value in some columns.
- Cleaning decisions already made (apply them exactly): drop zero-guest bookings, the negative and €5,400 rates, bookings with more than 4 adults, and "Undefined" segment or channel. Fill blank children with 0. Recode "NULL" country to "Unknown", agent and company to yes/no flags, and meal "Undefined" to "SC". Drop `reservation_status`, `reservation_status_date` and `assigned_room_type` (leakage). Expected result: 119,187 rows, 37.1% cancelled.
- Research questions:
  - RQ1: AUC ≥ 0.80 on 2017 bookings, beating the always-"no" baseline.
  - RQ2: the five characteristics that raise risk most, and by how much.
  - RQ3: share of cancellations caught in the riskiest 20% of bookings (target ≥ 40%; random = 20%).

**Task**
1. Split by time: train on 2015–16 arrivals, test on 2017. Never use a random split.
2. Fit logistic regression (baseline, odds ratios), a decision tree, a random forest and gradient boosting.
3. Run leakage tests: add parking requests, deposit type, guest country and booking changes back one at a time, then run with and without the duplicate rows. Report how the results change.
4. Answer RQ1–RQ3 and translate the risk score into a deposit rule and a weekly overbooking forecast. Compare the forecast with the "bookings × average rate" rule.
5. Build a Streamlit app for a non-technical revenue manager: (1) score a single booking with a plain-English action and "what would change the risk" levers, (2) rank an arrivals list for review, (3) show how reliable the model is.

**Constraints**
- Use only information known at the moment of booking. If a column may be recorded or updated later, exclude it and say why.
- Python, pandas and scikit-learn. The app must deploy on Streamlit Community Cloud from a GitHub repo. Train the model inside the app from the dataset (cached), so there's no pickled model to break across library versions.
- Plain language in the app: percentages, not log-odds. Every number shown must come from the code, never be typed in by hand without being computed first.
- Style: deep teal #0f3b3a and amber #e6b04a.

**Output format**
`app.py`, `requirements.txt`, the cleaned dataset, the cleaning and modeling scripts, a results table, and a short explanation of each choice.

**Quality checks**
- Confirm the cleaned row count and cancellation rate match the expected values.
- Report AUC, precision, recall and top-20% capture for every model on the 2017 test set only.
- Flag any result that looks too good (a likely leak) and any feature whose relationship changes between training and test years.
- Test the app headlessly before handing it over.

---

### How the prompt evolved (iterations). *Edit this so it matches your own experience*
1. **Part I (scoping):** the prompt focused on exploring and cleaning the data. It surfaced the leakage columns (`reservation_status` and others) and the case for a time-based split instead of a random one.
2. **Added the booking-time constraint and the time-based split** as hard rules for Part II.
3. **Added the leakage tests and quality checks.** These surfaced the parking, deposit and duplicate effects, and the unstable "previous cancellation" feature.
4. **Added the decision-maker framing** (actions, what-if levers, weekly forecast vs. the average rule) so the app answers "what do I do?" and not just "what's the probability?"
