"""
Seattle Airbnb Pricing Advisor: core logic.

This file is a direct port of the team notebook (seattle_airbnb_price_range.ipynb).
It has two halves:

  1. TRAINING (used by train.py): Steps 1 to 9 of the notebook. Cleans both snapshots, builds the
     features, splits by host, trains the main ("after") and new-host LightGBM models, calibrates
     the range by room type, picks the summer method, and saves everything to the model/ folder.

  2. PREDICTION (used by app.py): Step 10 of the notebook. Loads the saved model/ folder and turns
     a host's answers into the regular and summer ranges, the price check, the top 3 reasons and the
     5 similar listings.

The saved models are plain LightGBM text files and JSON/CSV, so they work across library versions.
"""

import json
import os

import numpy as np
import pandas as pd
import lightgbm as lgb

SEED = 42
DOWNTOWN_LAT, DOWNTOWN_LON = 47.6062, -122.3321

# ---------------------------------------------------------------------------------------------
# Feature definitions (Step 2 of the notebook)
# ---------------------------------------------------------------------------------------------
AMENITIES = {
    "has_free_parking":     "free parking on premises|free parking garage on premises",
    "has_washer":           "(?<!dish)washer",
    "has_dryer":            "(?<!hair )dryer",
    "has_ac":               "air conditioning",
    "has_dishwasher":       "dishwasher",
    "has_bathtub":          "bathtub",
    "has_private_entrance": "private entrance",
    "has_workspace":        "workspace",
    "has_hot_tub":          "hot tub",
    "has_pool":             "\\bpool\\b(?! table)",
}
KEYWORDS = {
    "view":      r"\bviews?\b",
    "luxury":    "luxur",
    "renovated": "renovat|remodel",
    "water":     r"\blake\b|waterfront|puget sound",
    "modern":    "modern",
    "cozy":      "cozy|cosy",
    "basement":  "basement|lower level|daylight",
    "studio":    "studio",
    "family":    "family",
    "parking":   "parking",
}
KEYWORD_FEATURES = ["kw_" + w for w in KEYWORDS]
ACTIVITY_FEATURES = ["estimated_occupancy_l365d", "number_of_reviews_ltm", "availability_30", "availability_365"]
CATEGORY_FEATURES = ["season", "area", "room_type", "property_group", "license_group"]
NUMBER_FEATURES = [
    "latitude", "longitude", "km_to_downtown",
    "accommodates", "bedrooms", "beds", "bathrooms_num", "shared_bath",
    "amenity_count", *AMENITIES.keys(),
    "review_scores_rating", "review_scores_cleanliness", "review_scores_location",
    "review_scores_value", "number_of_reviews", "has_ratings",
    "is_superhost", "years_as_host", "host_listings", "minimum_nights",
    "checkin_weekday", "lead_days", "nights_quoted",
] + KEYWORD_FEATURES + ACTIVITY_FEATURES
FEATURES = CATEGORY_FEATURES + NUMBER_FEATURES          # 51 inputs, main ("after") model

HISTORY_FEATURES = ["review_scores_rating", "review_scores_cleanliness", "review_scores_location",
                    "review_scores_value", "number_of_reviews", "has_ratings", "is_superhost",
                    "years_as_host", "host_listings", *ACTIVITY_FEATURES]
NEW_HOST_FEATURES = [f for f in FEATURES if f not in HISTORY_FEATURES]   # 38 inputs, new-host model

TUNED_SETTINGS = dict(n_estimators=1200, learning_rate=0.02, num_leaves=31, min_child_samples=30,
                      colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                      random_state=SEED, verbose=-1)

QUOTE_FEATURES = ["checkin_weekday", "lead_days", "nights_quoted"]
NICE_NAMES = {
    "accommodates": "number of guests", "bedrooms": "bedrooms", "beds": "beds", "bathrooms_num": "bathrooms",
    "shared_bath": "shared bathroom", "property_group": "property type", "area": "area", "room_type": "room type",
    "latitude": "exact location", "longitude": "exact location", "km_to_downtown": "distance to downtown",
    "amenity_count": "number of amenities", "review_scores_rating": "rating", "number_of_reviews": "number of reviews",
    "has_ratings": "has reviews or not", "is_superhost": "Superhost", "years_as_host": "years as host",
    "host_listings": "number of listings the host has", "minimum_nights": "minimum nights",
    "estimated_occupancy_l365d": "nights booked last year", "number_of_reviews_ltm": "reviews in last 12 months",
    "availability_30": "open nights next 30 days", "availability_365": "open nights next year",
    "review_scores_cleanliness": "cleanliness rating", "review_scores_location": "location rating",
    "review_scores_value": "value rating", "license_group": "license",
    **{a: a.replace("has_", "").replace("_", " ") for a in AMENITIES},
    **{"kw_" + w: f'"{w}" in description' for w in KEYWORDS},
}

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

MILES_PER_DEG_LAT = 69.0     # one degree of latitude is about 69 miles
MILES_PER_DEG_LON = 46.6     # in Seattle one degree of longitude is about 46.6 miles
SUMMER_MARGIN = 1.0          # the model must beat the simple ratio rule by this many percentage points to be chosen
UNSUPPORTED_ROOM = "Shared room"   # too few in the data (18 in both seasons) for a price we can stand behind
VALUE_SHOWN = {"bedrooms", "accommodates", "bathrooms_num"}   # reasons that also show the host's own value
INVALID_ADDRESS = ("Invalid address, location not in Seattle. Enter a street address in Seattle, WA "
                   "(for example 1234 Pine St), or leave it empty to use the centre of your area.")
OUTSIDE_SEATTLE = ("This address is in {city}, outside Seattle. The advisor only prices homes in Seattle, WA. "
                   "Enter a Seattle street address, or leave it empty to use the centre of your area.")
LOOKUP_DOWN = ("The address lookup is not available right now. Try again in a minute, "
               "or leave the address empty to use the centre of your area.")


# =============================================================================================
# PART 1. TRAINING (notebook Steps 1 to 9)
# =============================================================================================
def load_and_clean(june_file, sep_file, verbose=True):
    """Steps 1a to 1d: load both snapshots, parse price and quote details, apply the cleaning rules."""
    june = pd.read_csv(june_file)
    sep = pd.read_csv(sep_file)
    june["season"] = "June"
    sep["season"] = "September"

    for df in [june, sep]:
        price_text = df["price"].astype("string").str.replace("$", "", regex=False).str.replace(",", "", regex=False)
        df["price"] = pd.to_numeric(price_text, errors="coerce").astype(float)
        checkin = pd.to_datetime(df["price_quote_checkin_date"])
        checkout = pd.to_datetime(df["price_quote_checkout_date"])
        scraped = pd.to_datetime(df["last_scraped"])
        df["checkin_weekday"] = checkin.dt.dayofweek
        df["lead_days"] = (checkin - scraped).dt.days
        df["nights_quoted"] = (checkout - checkin).dt.days

    def clean(df):
        counts = [("raw data", len(df))]
        df = df[df["source"] != "previous scrape"]; counts.append(("drop 'previous scrape'", len(df)))
        df = df[df["price"].notna()];               counts.append(("drop missing price", len(df)))
        df = df[df["room_type"] != "Hotel room"];   counts.append(("drop hotel rooms", len(df)))
        df = df[df["minimum_nights"] < 30];         counts.append(("drop minimum_nights >= 30", len(df)))
        df = df[df["nights_quoted"] <= 7];          counts.append(("drop quotes > 7 nights", len(df)))
        if verbose:
            print(df["season"].iloc[0])
            for label, n in counts:
                print(f"  {label:27s} {n}")
        return df

    data = pd.concat([clean(june), clean(sep)], ignore_index=True)
    if verbose:
        print(f"Total rows: {len(data)}   Different listings: {data['id'].nunique()}")
    return data


def build_features(data):
    """Step 2: target, location, bathrooms, amenities, reviews/host/license and description words."""
    data = data.copy()
    data["log_price"] = np.log(data["price"])
    data["area"] = data["neighbourhood_group_cleansed"]
    data["km_to_downtown"] = np.sqrt(((data["latitude"] - DOWNTOWN_LAT) * 111) ** 2 +
                                     ((data["longitude"] - DOWNTOWN_LON) * 75) ** 2)

    bath_text = data["bathrooms_text"].fillna("").astype(str).str.lower()
    data["bathrooms_num"] = bath_text.str.extract(r"(\d+\.?\d*)")[0].astype(float)
    data.loc[bath_text.str.contains("half") & data["bathrooms_num"].isna(), "bathrooms_num"] = 0.5
    data["shared_bath"] = bath_text.str.contains("shared").astype(int)

    amenity_text = data["amenities"].astype(str).str.lower()
    data["amenity_count"] = data["amenities"].astype(str).str.count('", "') + 1
    for column, pattern in AMENITIES.items():
        data[column] = amenity_text.str.contains(pattern).astype(int)

    data["has_ratings"] = data["review_scores_rating"].notna().astype(int)
    data["is_superhost"] = (data["host_is_superhost"] == "t").astype(int)
    data["years_as_host"] = data["hosts_time_as_host_years"]
    data["host_listings"] = data["calculated_host_listings_count"]

    license_text = data["license"].fillna("missing").astype(str).str.lower()
    data["license_group"] = "licensed"
    data.loc[license_text.str.contains("exempt"), "license_group"] = "exempt"
    data.loc[license_text == "missing", "license_group"] = "missing"

    words = (data["name"].fillna("").astype(str) + " " + data["description"].fillna("").astype(str)).str.lower()
    for word, pattern in KEYWORDS.items():
        data["kw_" + word] = words.str.contains(pattern).astype(int)
    return data


def _how_much_to_widen(miss):
    n = len(miss)
    return float(np.quantile(miss, min(1, np.ceil((n + 1) * 0.80) / n)))


def _train_version(fit, calib, features, category_values):
    """Step 6c: 10% / 90% quantile models + huber typical model, conformal widening by room type."""
    models = {
        "low":     lgb.LGBMRegressor(objective="quantile", alpha=0.10, **TUNED_SETTINGS).fit(fit[features], fit["log_price"]),
        "high":    lgb.LGBMRegressor(objective="quantile", alpha=0.90, **TUNED_SETTINGS).fit(fit[features], fit["log_price"]),
        "typical": lgb.LGBMRegressor(objective="huber", alpha=0.3, **TUNED_SETTINGS).fit(fit[features], fit["log_price"]),
    }
    y = calib["log_price"].values
    miss = np.maximum(models["low"].predict(calib[features]) - y, y - models["high"].predict(calib[features]))
    overall = _how_much_to_widen(miss)
    widen = {}
    for room in category_values["room_type"]:
        is_room = (calib["room_type"] == room).values
        widen[room] = _how_much_to_widen(miss[is_room]) if is_room.sum() >= 30 else overall
    return {"models": models, "widen": widen, "features": features}


def _range_from_kit(kit, rows):
    """Step 6d: model output -> dollar range, rounded outward to $5 (works for sklearn models or Boosters)."""
    X = rows[kit["features"]]
    widen = rows["room_type"].astype(str).map(kit["widen"]).values
    log_low = kit["models"]["low"].predict(X) - widen
    log_typical = kit["models"]["typical"].predict(X)
    log_high = kit["models"]["high"].predict(X) + widen
    low = np.floor(np.exp(log_low) / 5) * 5
    typical = np.round(np.exp(log_typical) / 5) * 5
    high = np.ceil(np.exp(log_high) / 5) * 5
    typical = np.clip(typical, low, high)
    return low, typical, high


def _scorecard(df, low, typical, high):
    return {
        "rows": int(len(df)),
        "coverage": float(((df["price"] >= df[low]) & (df["price"] <= df[high])).mean()),
        "median width ($)": float((df[high] - df[low]).median()),
        "MAE ($)": float((df[typical] - df["price"]).abs().mean()),
        "median % error": float(((df[typical] - df["price"]).abs() / df["price"]).median() * 100),
    }


def _with_season(rows, season, category_values):
    rows = rows.copy()
    rows["season"] = pd.Categorical([season] * len(rows), categories=category_values["season"])
    return rows


def _june_errors(rows, kit, matched, ratios, category_values):
    """Median % error of two ways to predict the June price of September rows that also have a real June price:
    the model with season = June, and the simple rule (model's September price x real ratio of the room type)."""
    rows = rows[rows["id"].isin(matched["id"])]
    real_june = rows[["id"]].merge(matched[["id", "price_june"]], on="id")["price_june"].values
    _, model_june, _ = _range_from_kit(kit, _with_season(rows, "June", category_values))
    _, model_sep, _ = _range_from_kit(kit, _with_season(rows, "September", category_values))
    rule_june = model_sep * rows["room_type"].astype(str).map(ratios.to_dict()).values
    model_error = float(100 * np.median(np.abs(model_june - real_june) / real_june))
    rule_error = float(100 * np.median(np.abs(rule_june - real_june) / real_june))
    return int(len(rows)), model_error, rule_error


def choose_summer_method(kits, calib, fit, matched, train_matched, category_values, margin=SUMMER_MARGIN):
    """Notebook Step 7 and the summer-method choice, using CALIBRATION listings only (never the test set).

    Method "model": the model with season = June, except room types where its June/September ratio is more than
    0.10 away from the real ratio. Method "rule": the real ratio for every room type. The model is chosen only if it
    is at least `margin` percentage points better than the rule for BOTH the main and the new-host model."""
    real_ratio = train_matched.groupby("room_type")["summer_ratio"].median()
    fit_matched = matched[matched["id"].isin(fit["id"])]
    real_ratio_fit = fit_matched.groupby("room_type")["summer_ratio"].median()      # ratios the models never saw

    sep_calib = calib[calib["season"] == "September"]
    _, sep_typ, _ = _range_from_kit(kits["after"], _with_season(sep_calib, "September", category_values))
    _, jun_typ, _ = _range_from_kit(kits["after"], _with_season(sep_calib, "June", category_values))
    model_ratio = pd.Series(jun_typ / sep_typ, index=sep_calib["room_type"].astype(str).values).groupby(level=0).median()
    model_off = {r: round(float(real_ratio[r]), 3) for r in real_ratio.index
                 if r in model_ratio.index and r in real_ratio_fit.index and abs(model_ratio[r] - real_ratio_fit[r]) > 0.10}

    n_main, main_model, main_rule = _june_errors(sep_calib, kits["after"], matched, real_ratio_fit, category_values)
    n_new, new_model, new_rule = _june_errors(sep_calib, kits["new_host"], matched, real_ratio_fit, category_values)
    model_clearly_better = (main_model <= main_rule - margin) and (new_model <= new_rule - margin)
    if model_clearly_better:
        method, use_real_ratio = "model", model_off
    else:
        method, use_real_ratio = "rule", {r: round(float(v), 3) for r, v in real_ratio.items()}
    return {"method": method, "use_real_ratio": use_real_ratio, "margin": margin,
            "calibration": {"main": {"listings": n_main, "model_error": main_model, "rule_error": main_rule},
                            "new_host": {"listings": n_new, "model_error": new_model, "rule_error": new_rule}}}


def train_and_save(june_file, sep_file, out_dir=MODEL_DIR, verbose=True):
    """Runs notebook Steps 1 to 9 and saves everything the app needs to out_dir."""
    from sklearn.model_selection import GroupShuffleSplit

    data = build_features(load_and_clean(june_file, sep_file, verbose))

    # Step 3: same listing in June and September
    june_prices = data[data["season"] == "June"][["id", "price"]]
    sep_prices = data[data["season"] == "September"][["id", "price", "room_type"]]
    matched = june_prices.merge(sep_prices, on="id", suffixes=("_june", "_sep"))
    matched["summer_ratio"] = matched["price_june"] / matched["price_sep"]

    # Step 4: split by host, trim 1% / 99% per season (cut-offs from training data)
    train_rows, test_rows = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                                 .split(data, groups=data["host_id"]))
    train, test = data.iloc[train_rows].copy(), data.iloc[test_rows].copy()
    for season in ["June", "September"]:
        sp = train.loc[train["season"] == season, "price"]
        lo, hi = sp.quantile(0.01), sp.quantile(0.99)
        train = train[(train["season"] != season) | train["price"].between(lo, hi)]
        test = test[(test["season"] != season) | test["price"].between(lo, hi)]

    top_types = train["property_type"].value_counts().head(10).index.tolist()
    for df in (train, test):
        df["property_group"] = df["property_type"].where(df["property_type"].isin(top_types), "Other")
    category_values = {col: sorted(map(str, train[col].dropna().unique())) for col in CATEGORY_FEATURES}
    for df in (train, test):
        for col in CATEGORY_FEATURES:
            df[col] = pd.Categorical(df[col], categories=category_values[col])

    fit_rows, calib_rows = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                                .split(train, groups=train["host_id"]))
    fit, calib = train.iloc[fit_rows], train.iloc[calib_rows]
    if verbose:
        print(f"Model training rows: {len(fit)}  Calibration rows: {len(calib)}  Test rows: {len(test)}")

    # Step 5: baseline (group percentiles) - used only to report results
    def group_prices(df, keys):
        t = df.groupby(keys, observed=True)["price"].agg(
            base_low=lambda p: p.quantile(0.10), base_typical="median",
            base_high=lambda p: p.quantile(0.90), group_size="count").reset_index()
        return t[t["group_size"] >= 5].drop(columns="group_size")
    keys_d, keys_s = ["season", "area", "room_type", "accommodates"], ["season", "room_type", "accommodates"]
    base = test[keys_d].merge(group_prices(train, keys_d), on=keys_d, how="left")
    fallback = test[keys_s].merge(group_prices(train, keys_s), on=keys_s, how="left")
    for col in ["base_low", "base_typical", "base_high"]:
        test[col] = base[col].fillna(fallback[col]).fillna(train["price"].median()).values

    # Step 6: main model and new-host model
    if verbose:
        print("Training the main model (3 LightGBM models)...")
    kits = {"after": _train_version(fit, calib, FEATURES, category_values)}
    if verbose:
        print("Training the new-host model (3 LightGBM models)...")
    kits["new_host"] = _train_version(fit, calib, NEW_HOST_FEATURES, category_values)

    new_calib = calib[calib["has_ratings"] == 0]
    _, new_calib_typical, _ = _range_from_kit(kits["new_host"], new_calib)
    new_listing_premium = float(100 * (np.median(new_calib["price"] / new_calib_typical) - 1))

    # Step 7 + summer method: chosen on CALIBRATION listings only (the test set is never used to choose)
    train_matched = matched[matched["id"].isin(train["id"])]
    summer = choose_summer_method(kits, calib, fit, matched, train_matched, category_values)
    use_real_ratio = summer["use_real_ratio"]
    summer_method = summer["method"]

    # Step 9 (report only): how the two summer methods do on the test hosts
    real_ratio = train_matched.groupby("room_type")["summer_ratio"].median()
    sep_test = test[test["season"] == "September"]
    n_test_both, model_error, rule_error = _june_errors(sep_test, kits["after"], matched, real_ratio, category_values)
    both = sep_test[sep_test["id"].isin(matched["id"])]

    # Step 9: evaluation on the test hosts (reported in the app's "How it works" tab)
    test["low"], test["typical"], test["high"] = _range_from_kit(kits["after"], test)
    test["new_low"], test["new_typical"], test["new_high"] = _range_from_kit(kits["new_host"], test)
    results = {"Baseline": _scorecard(test, "base_low", "base_typical", "base_high"),
               "Main model": _scorecard(test, "low", "typical", "high"),
               "New-host model (all test hosts as new hosts)": _scorecard(test, "new_low", "new_typical", "new_high")}
    area_scores = {str(a): _scorecard(g, "low", "typical", "high")
                   for a, g in test.groupby("area", observed=True)}
    room_scores = {str(r): _scorecard(g, "low", "typical", "high")
                   for r, g in test.groupby("room_type", observed=True)}

    # ---- Save everything the app needs
    os.makedirs(out_dir, exist_ok=True)
    for version, kit in kits.items():
        for part, model in kit["models"].items():
            model.booster_.save_model(os.path.join(out_dir, f"{version}_{part}.txt"))

    area_centre = train.groupby("area", observed=True)[["latitude", "longitude"]].median()
    meta = {
        "category_values": category_values,
        "top_types": top_types,
        "area_centre": {str(a): [float(r.latitude), float(r.longitude)] for a, r in area_centre.iterrows()},
        "median_amenity_count": float(train["amenity_count"].median()),
        "availability_30_median": float(train["availability_30"].median()),
        "availability_365_median": float(train["availability_365"].median()),
        "widen": {v: kit["widen"] for v, kit in kits.items()},
        "features": {v: kit["features"] for v, kit in kits.items()},
        "use_real_ratio": use_real_ratio,
        "new_listing_premium": new_listing_premium,
        "summer_check": {"model_median_pct_error": model_error, "rule_median_pct_error": rule_error,
                         "listings_checked": int(len(both))},          # test hosts: reported only, never used to choose
        "summer_method": summer_method,                                 # "rule" or "model", chosen on calibration listings
        "summer_calibration": summer["calibration"],
        "results": results,
        "area_scores": area_scores,
        "room_scores": room_scores,
        "matched_listings": int(len(matched)),
        "rows": {"fit": int(len(fit)), "calib": int(len(calib)), "test": int(len(test))},
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    sep_cols = ["id", "listing_url", "name", "area", "room_type", "property_type", "accommodates", "bedrooms",
                "bathrooms_text", "review_scores_rating", "number_of_reviews", "price", "latitude", "longitude"]
    sep_all = data[data["season"] == "September"]
    sep_all[[c for c in sep_cols if c in sep_all.columns]].to_csv(
        os.path.join(out_dir, "september_listings.csv"), index=False)

    if verbose:
        print("\nTest-host results (compare with notebook Step 9):")
        print(pd.DataFrame(results).round(2).to_string())
        print(f"\nSummer method chosen on calibration listings: {summer_method}")
        for name, c in summer["calibration"].items():
            print(f"  {name}: model {c['model_error']:.2f}% vs simple ratio rule {c['rule_error']:.2f}% "
                  f"median error ({c['listings']} calibration listings)")
        print(f"Summer on the test hosts (report only): model {model_error:.1f}% vs simple ratio rule {rule_error:.1f}%")
        print("Summer ratios used:", use_real_ratio)
        print(f"Brand-new listings ask about {new_listing_premium:.0f}% more than the typical price")
        print(f"\nSaved the model bundle to {out_dir}")
    return meta


# =============================================================================================
# PART 2. PREDICTION (notebook Step 10)
# =============================================================================================
class PricingAdvisor:
    """Loads the saved model/ folder and answers a host's question, like suggest_price() in the notebook."""

    def __init__(self, model_dir=MODEL_DIR):
        with open(os.path.join(model_dir, "meta.json")) as f:
            self.meta = json.load(f)
        m = self.meta
        self.category_values = m["category_values"]
        self.top_types = m["top_types"]
        self.area_centre = m["area_centre"]
        self.use_real_ratio = m["use_real_ratio"]
        self.new_listing_premium = m["new_listing_premium"]
        self.kits = {}
        for version in ["after", "new_host"]:
            self.kits[version] = {
                "models": {part: lgb.Booster(model_file=os.path.join(model_dir, f"{version}_{part}.txt"))
                           for part in ["low", "typical", "high"]},
                "widen": m["widen"][version],
                "features": m["features"][version],
            }
        self.sep_listings = pd.read_csv(os.path.join(model_dir, "september_listings.csv"))
        # A box around all the listings (with a small margin): an address outside it cannot be priced
        s = self.sep_listings
        self.bounds = (s["latitude"].min() - 0.02, s["latitude"].max() + 0.02,
                       s["longitude"].min() - 0.02, s["longitude"].max() + 0.02)
        self._geolocator = None

    @property
    def summer_method(self):
        # "rule" or "model". Older model bundles did not store it: the notebook's rule was used for every room type.
        return self.meta.get("summer_method", "rule")

    # ---- lists for the dropdown menus
    @property
    def areas(self):
        return sorted(self.area_centre)

    @property
    def room_types(self):
        # shared rooms are left out: too few in the data for a reliable price
        return [r for r in self.category_values["room_type"] if r != UNSUPPORTED_ROOM]

    # ---- street address -> map point
    # Tries OpenStreetMap (Nominatim) first. If it is down, refuses the request (common on Streamlit Cloud, where
    # many apps share the same servers) or does not know the address, it tries the free US Census geocoder.
    def _nominatim(self, address):
        """Returns (lat, lon, city, is_street); (None, None, None, False) if not found; None if the service is down."""
        from geopy.exc import GeopyError
        from geopy.geocoders import Nominatim
        if self._geolocator is None:
            self._geolocator = Nominatim(user_agent="uw-msba-seattle-airbnb-pricing-advisor", timeout=10)
        try:
            found = self._geolocator.geocode(address, exactly_one=True, addressdetails=True, country_codes="us")
        except GeopyError:
            return None
        if found is None:
            return None, None, None, False
        parts = found.raw.get("address", {})
        city = parts.get("city") or parts.get("town") or parts.get("municipality") or parts.get("village")
        return float(found.latitude), float(found.longitude), city, "road" in parts

    def _census(self, address):
        """Same answer as _nominatim, from the US Census geocoder (free, no key, US street addresses only)."""
        import requests
        try:
            reply = requests.get("https://geocoding.geo.census.gov/geocoder/locations/onelineaddress",
                                 params={"address": address, "benchmark": "Public_AR_Current", "format": "json"},
                                 timeout=10)
            reply.raise_for_status()
            matches = reply.json()["result"]["addressMatches"]
        except (requests.RequestException, ValueError, KeyError):
            return None
        if not matches:
            return None, None, None, False
        match = matches[0]
        parts = match.get("addressComponents", {})
        return (float(match["coordinates"]["y"]), float(match["coordinates"]["x"]),
                parts.get("city"), bool(parts.get("streetName")))

    def locate_address(self, address):
        """Returns (latitude, longitude, problem). problem is None for a valid Seattle street address."""
        osm = self._nominatim(address)
        if osm is not None and osm[0] is not None:
            found = osm
        else:
            census = self._census(address)
            if census is not None and census[0] is not None:
                found = census
            elif osm is None and census is None:      # both services are down: not the host's fault
                return None, None, LOOKUP_DOWN
            else:                                     # neither service knows this address
                return None, None, INVALID_ADDRESS
        lat, lon, city, is_street = found
        if city and city.strip().lower() != "seattle":
            return None, None, OUTSIDE_SEATTLE.format(city=city.strip().title())
        lat_min, lat_max, lon_min, lon_max = self.bounds
        inside_box = lat_min <= lat <= lat_max and lon_min <= lon <= lon_max
        if not city or not inside_box or not is_street:   # is_street: a street address, not just "Seattle"
            return None, None, INVALID_ADDRESS
        return lat, lon, None

    @property
    def property_types(self):
        return self.top_types + ["Other"]

    # ---- 10a. host answers -> one row of model inputs
    def make_listing(self, area, room_type, guests, bedrooms, bathrooms, beds=None, property_type="Entire rental unit",
                     shared_bath=False, amenities=(), rating=None, number_of_reviews=0, superhost=False,
                     years_as_host=0, latitude=None, longitude=None, description_words=(),
                     booked_nights_last_year=0, reviews_last_12_months=0,
                     open_nights_next_30=None, open_nights_next_365=None, season="September"):
        if latitude is None or longitude is None:
            latitude, longitude = self.area_centre[area]
        row = {
            "area": area, "room_type": room_type,
            "property_group": property_type if property_type in self.top_types else "Other",
            "license_group": "licensed",
            "latitude": latitude, "longitude": longitude,
            "km_to_downtown": np.sqrt(((latitude - DOWNTOWN_LAT) * 111) ** 2 + ((longitude - DOWNTOWN_LON) * 75) ** 2),
            "accommodates": guests, "bedrooms": bedrooms, "beds": beds if beds else bedrooms,
            "bathrooms_num": bathrooms, "shared_bath": int(shared_bath),
            "amenity_count": self.meta["median_amenity_count"],
            "review_scores_rating": rating, "review_scores_cleanliness": rating,
            "review_scores_location": rating, "review_scores_value": rating,
            "number_of_reviews": number_of_reviews, "has_ratings": int(rating is not None),
            "is_superhost": int(superhost), "years_as_host": years_as_host, "host_listings": 1,
            "minimum_nights": 2,
            "checkin_weekday": 1, "lead_days": 14, "nights_quoted": 2,   # standard stay: Tuesday, 14 days ahead, 2 nights
        }
        for amenity in AMENITIES:
            row[amenity] = int(amenity in amenities)
        for word in KEYWORDS:
            row["kw_" + word] = int(word in description_words)
        row["estimated_occupancy_l365d"] = booked_nights_last_year
        row["number_of_reviews_ltm"] = reviews_last_12_months
        row["availability_30"] = (open_nights_next_30 if open_nights_next_30 is not None
                                  else self.meta["availability_30_median"])
        row["availability_365"] = (open_nights_next_365 if open_nights_next_365 is not None
                                   else self.meta["availability_365_median"])
        listing = pd.DataFrame([row])
        listing["season"] = season
        for col in CATEGORY_FEATURES:
            listing[col] = pd.Categorical(listing[col], categories=self.category_values[col])
        listing[NUMBER_FEATURES] = listing[NUMBER_FEATURES].astype(float)
        return listing

    def predict_range(self, listing, version):
        low, typical, high = _range_from_kit(self.kits[version], listing)
        return float(low[0]), float(typical[0]), float(high[0])

    # ---- 10b. both seasons
    def both_season_ranges(self, listing, room_type, version):
        low, typical, high = self.predict_range(listing, version)
        if room_type in self.use_real_ratio:
            r = self.use_real_ratio[room_type]
            summer = (np.floor(low * r / 5) * 5, np.round(typical * r / 5) * 5, np.ceil(high * r / 5) * 5)
        else:
            june = listing.copy()
            june["season"] = pd.Categorical(["June"], categories=self.category_values["season"])
            summer = self.predict_range(june, version)
        return {"September": (low, typical, high), "June": tuple(float(x) for x in summer)}

    # ---- 8a. top reasons (LightGBM contributions = SHAP values on the typical-price model)
    def top_reasons(self, listing, version, how_many=3):
        kit = self.kits[version]
        contrib = kit["models"]["typical"].predict(listing[kit["features"]], pred_contrib=True)[0][:-1]
        effects = pd.Series(contrib, index=kit["features"]).drop(QUOTE_FEATURES + ["season"])
        # latitude and longitude share the label "exact location"; log effects add up, so we combine them
        effects = effects.groupby(lambda f: NICE_NAMES.get(f, f)).sum()
        biggest = effects.abs().sort_values(ascending=False).index[:how_many]
        return [(name, float(100 * (np.exp(effects[name]) - 1))) for name in biggest]

    # ---- 8a (plain words). reasons as sentences with a $ amount
    def reasons_in_words(self, listing, version, typical_price, how_many=3):
        """Each effect is measured against a typical Seattle listing (not "what if you changed this one thing")."""
        kit = self.kits[version]
        contrib = kit["models"]["typical"].predict(listing[kit["features"]], pred_contrib=True)[0][:-1]
        effects = pd.Series(contrib, index=kit["features"]).drop(QUOTE_FEATURES + ["season"])
        sentences = []
        # latitude and longitude share the label "exact location"; log effects add up, so we combine them
        grouped = {}
        for feature, effect in effects.items():
            grouped.setdefault(NICE_NAMES.get(feature, feature), []).append((feature, effect))
        combined = pd.Series({name: sum(e for _, e in items) for name, items in grouped.items()})
        for name in combined.abs().sort_values(ascending=False).index[:how_many]:
            effect = float(combined[name])
            percent = 100 * (np.exp(effect) - 1)
            dollars = typical_price * (1 - np.exp(-effect))        # the same effect in $: typical price minus the price without it
            amount = 5 * round(abs(dollars) / 5)                   # nearest $5
            amount_text = f"about ${amount:,.0f} a night" if amount >= 5 else "less than $5 a night"
            shown = grouped[name][0][0]
            label = name
            if len(grouped[name]) == 1 and shown in VALUE_SHOWN:
                label += f" ({listing[shown].iloc[0]:g})"           # e.g. "bathrooms (1)"
            verb = "raises" if effect > 0 else "lowers"
            sentences.append(f"{label[0].upper() + label[1:]} {verb} your price by about {abs(percent):.0f}% "
                             f"({amount_text}) compared with a typical Seattle listing.")
        return sentences

    # ---- 8b. similar listings (same bedrooms first, distances in miles)
    def similar_listings(self, room_type, guests, bedrooms, latitude, longitude, how_many=5):
        s = self.sep_listings
        pool = s[(s["room_type"] == room_type) & (s["accommodates"].between(guests - 1, guests + 1))].copy()
        pool["miles_away"] = np.sqrt(((pool["latitude"] - latitude) * MILES_PER_DEG_LAT) ** 2 +
                                     ((pool["longitude"] - longitude) * MILES_PER_DEG_LON) ** 2)
        nearby, radius, bedroom_gap = pool.iloc[0:0], 2.0, 1
        for bedroom_gap in [0, 1]:                      # first the SAME number of bedrooms; if too few, allow +/- 1
            same_size = pool[(pool["bedrooms"] - bedrooms).abs() <= bedroom_gap]
            for radius in [1.0, 2.0]:                   # first look within 1 mile; if fewer than 5 found, try 2 miles
                nearby = same_size[same_size["miles_away"] <= radius]
                if len(nearby) >= how_many:
                    break
            if len(nearby) >= how_many:
                break
        return nearby.sort_values("miles_away").head(how_many), radius, bedroom_gap

    # ---- 10d. the full answer
    def suggest_price(self, area, room_type, guests, bedrooms, bathrooms, your_price=None, season="September",
                      latitude=None, longitude=None, **kwargs):
        if room_type == UNSUPPORTED_ROOM:
            raise ValueError("Shared rooms are not supported: there are too few in the data for a reliable price.")
        if latitude is None or longitude is None:
            latitude, longitude = self.area_centre[area]
        listing = self.make_listing(area, room_type, guests, bedrooms, bathrooms,
                                    latitude=latitude, longitude=longitude, **kwargs)
        is_new_host = (kwargs.get("rating") is None and kwargs.get("number_of_reviews", 0) == 0 and
                       kwargs.get("booked_nights_last_year", 0) == 0 and kwargs.get("reviews_last_12_months", 0) == 0)
        version = "new_host" if is_new_host else "after"
        ranges = self.both_season_ranges(listing, room_type, version)

        verdict = None
        if your_price is not None:
            low, typical, high = ranges[season]
            if your_price < low:
                verdict = ("too low", low - your_price)
            elif your_price > high:
                verdict = ("too high", your_price - high)
            else:
                verdict = ("reasonable", 0.0)

        similar, radius, bedroom_gap = self.similar_listings(room_type, guests, bedrooms, latitude, longitude)
        return {
            "ranges": ranges,
            "verdict": verdict,
            "season": season,
            "your_price": your_price,
            "is_new_host": is_new_host,
            "version": version,
            "reasons": self.reasons_in_words(listing, version, ranges["September"][1]),
            "similar": similar,
            "search_radius_miles": radius,
            "bedroom_gap": bedroom_gap,
            "latitude": latitude, "longitude": longitude,
        }
