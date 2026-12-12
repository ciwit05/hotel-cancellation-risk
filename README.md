# Booking Cancellation Risk: Streamlit app

QM 389 · Individual Project, Part II

## Files
| File | What it is |
|---|---|
| `app.py` | The Streamlit app. It trains the model from the CSV when it starts (cached). |
| `requirements.txt` | Pinned library versions |
| `clean_hotels.csv` | Cleaned dataset (119,187 bookings), the output of `clean_hotels.py` |
| `.streamlit/config.toml` | Teal theme |
| `final_prompt.md` | Final prompt engineered for the solution |
| `analysis/` | `clean_hotels.py`, `model_hotels.py`, `rq2_scenario.py`, `results.csv` |

## Deploy on Streamlit Community Cloud (about 10 minutes)
1. Create a **public GitHub repository** (for example `hotel-cancellation-risk`) and upload every file in this folder, keeping the `.streamlit` folder. On a Mac, press Cmd+Shift+. in Finder to see hidden folders.
2. Go to **share.streamlit.io**, sign in with GitHub, and click **Create app → Deploy a public app from GitHub**.
3. Repository: your repo · Branch: `main` · Main file path: `app.py`.
4. Open **Advanced settings** and set **Python version to 3.13**, the version the pinned libraries were tested on.
5. Click **Deploy**. The first build takes 2–4 minutes, and the first page load trains the model in about 10 seconds.
6. Copy the URL (`https://<your-name>-hotel-cancellation-risk.streamlit.app`) into the deck's cover and demo slides.

If the build fails on a version pin, change the `==` in `requirements.txt` to `>=` for that library and redeploy.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
