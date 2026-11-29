# Seattle Airbnb Pricing Advisor (Streamlit app)

A web page for Seattle Airbnb hosts. Enter a listing and get:

- a **suggested nightly range** for the regular season (September) and summer (June), or
- a **price check** (too high / too low / reasonable) if you type your own price,
- plus the **top 3 reasons**, **5 similar nearby listings** (table and map) and a **range chart**.

Homes with no reviews and no bookings automatically get the **new-host model** and the starting-price tip.
This follows Step 10 of the project plan. All the modelling code comes from `seattle_airbnb_price_range.ipynb`.

## Files

| File | What it does |
|---|---|
| `advisor_core.py` | The notebook code as functions. Training = notebook Steps 1–9; prediction = Step 10 (`suggest_price`) |
| `train.py` | Trains on the two Inside Airbnb CSVs and saves the `model/` folder |
| `app.py` | The Streamlit page |
| `requirements.txt` | Libraries Streamlit Cloud installs |
| `model/` | *Created by `train.py`*: 6 LightGBM model files, `meta.json`, `september_listings.csv` (~20 MB) |

## Step 1. Train the models (once, ~1 minute)

**In Google Colab** (easiest):

1. Open a new Colab notebook. In the folder panel, upload `advisor_core.py`, `train.py`, `june_listings.csv` and `sep_listings.csv`.
2. Run:
   ```
   !pip install -q lightgbm
   !python train.py --june june_listings.csv --sep sep_listings.csv
   !zip -r model.zip model
   ```
3. Check that the printed test results match the notebook's Step 9 (about **$82 MAE**, **78% coverage**, **$190 median width** for the main model; new listings ask about 12% more). The summer method (simple ratio rule or model) is now chosen on **calibration** listings, not the test set; the printout shows both calibration errors and the method chosen. If the rule is chosen, the ratios are about 1.22 / 1.16 / 1.04.
4. Download `model.zip` and unzip it next to `app.py`.

**Or on a laptop:** `pip install -r requirements.txt`, then the same `python train.py ...` command.

## Step 2. Try it locally (optional)

```
pip install -r requirements.txt
streamlit run app.py
```

## Step 3. Publish free on Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `advisor_core.py`, `train.py`, `requirements.txt`, `README.md`, `.gitignore` and the whole `model/` folder.
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app → Deploy a public app from GitHub**.
3. Pick the repository, branch `main`, main file `app.py`, then **Deploy**. The first start takes a few minutes.
4. Copy the app URL for the Demo Day submission.

*Alternative:* instead of `model/`, put the two CSVs in a `data/` folder in the repo (remove the `data/*.csv` line from `.gitignore`). The app then trains itself the first time it starts.

## Demo ideas (2-minute live segment)

1. **New host, no price:** Capitol Hill, Entire home/apt, 4 guests, 2 bedrooms, 1 bathroom, Entire rental unit, washer + dryer + workspace. The notebook gives **$165–$330, typical $220** (summer $200–$405).
2. **Price check:** same home at **$550** → *Too high*.
3. **Existing host:** Ballard, Private room, 2 guests, 1 bedroom, shared bath, rating 4.9, 80 reviews, Superhost, 250 booked nights → $60 is *Too low*.
4. **Limitations:** switch the area to **Northgate** to show the warning note. Shared rooms are not offered (too few in the data). Try an address outside Seattle (for example in Bellevue) to show the "Invalid address, location not in Seattle" message.

## Address lookup

The page takes a street address instead of latitude and longitude. It looks the address up with OpenStreetMap (Nominatim, through `geopy`) and accepts it only if it is a street address in Seattle. Unknown or non-Seattle addresses show "Invalid address, location not in Seattle". If the lookup service is down, the page says so instead. The service is free and rate-limited, which is fine for a class demo; for heavier use, switch to a paid geocoder. Addresses are not stored.

## Differences from the notebook

- Reasons: latitude and longitude are combined into one "exact location" reason, so it is not listed twice. Amenities and description words get readable names.
- The "How it works" tab shows the test-host results saved during training.
- Everything else (cleaning, features, split, settings, calibration, summer ratio, standard stay, new-host rule) is unchanged.
