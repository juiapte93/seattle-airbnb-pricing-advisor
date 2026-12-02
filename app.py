"""
Seattle Airbnb Pricing Advisor: Streamlit web page (Plan Step 10).

Run locally:   streamlit run app.py
The page loads the trained models from the model/ folder (made by train.py).
"""
import os

import altair as alt
import pandas as pd
import streamlit as st

from advisor_core import (AMENITIES, KEYWORDS, LOOKUP_DOWN, MILES_PER_DEG_LAT, MILES_PER_DEG_LON, MODEL_DIR,
                          PricingAdvisor, train_and_save)

st.set_page_config(page_title="Seattle Airbnb Pricing Advisor", page_icon="🏠", layout="wide")

# Chart colours (validated default palette): range band, typical-price dot, host's price
RANGE_COLOUR, TYPICAL_COLOUR, HOST_COLOUR = "#84b9f3", "#1b64be", "#f47230"
SEASON_LABEL = {"September": "Regular season (September)", "June": "Summer (June)"}
AMENITY_LABELS = {
    "has_free_parking": "Free parking on the property", "has_washer": "Washer", "has_dryer": "Dryer",
    "has_ac": "Air conditioning", "has_dishwasher": "Dishwasher", "has_bathtub": "Bathtub",
    "has_private_entrance": "Private entrance", "has_workspace": "Dedicated workspace",
    "has_hot_tub": "Hot tub", "has_pool": "Pool",
}
WORD_LABELS = {"view": "View", "luxury": "Luxury", "renovated": "Renovated / remodeled",
               "water": "Lake / waterfront / Puget Sound", "modern": "Modern", "cozy": "Cozy",
               "basement": "Basement / lower level", "studio": "Studio", "family": "Family", "parking": "Parking"}
PLAN_WEAK_AREAS = ["University District", "Northgate", "Seward Park"]   # Plan, Risk 3


# ---------------------------------------------------------------------------------------------
# Load the models (train them once from data/ if the model/ folder is missing)
# ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the pricing models...")
def load_advisor():
    if not os.path.exists(os.path.join(MODEL_DIR, "meta.json")):
        june, sep = "data/june_listings.csv", "data/sep_listings.csv"
        if not (os.path.exists(june) and os.path.exists(sep)):
            return None
        train_and_save(june, sep, MODEL_DIR, verbose=False)
    return PricingAdvisor(MODEL_DIR)


advisor = load_advisor()
if advisor is None:
    st.error("No trained model found. Run `python train.py --june june_listings.csv --sep sep_listings.csv` "
             "and commit the `model/` folder, or put the two CSV files in a `data/` folder.")
    st.stop()

meta = advisor.meta
weak_areas = sorted({a for a, s in meta["area_scores"].items() if s["rows"] >= 10 and s["coverage"] < 0.70}
                    or set(PLAN_WEAK_AREAS))


def money(x):
    return f"${x:,.0f}"


@st.cache_data(ttl=86400, show_spinner="Looking up the address...")
def lookup_address(address):
    # Successful lookups and "invalid address" answers are cached. A lookup that is down is not (it raises).
    lat, lon, problem = advisor.locate_address(address)
    if problem == LOOKUP_DOWN:
        raise RuntimeError(problem)
    return lat, lon, problem


# ---------------------------------------------------------------------------------------------
# Sidebar: the host's inputs (Plan Section 1)
# ---------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Your listing")
    area = st.selectbox("Area", advisor.areas, index=advisor.areas.index("Capitol Hill")
                        if "Capitol Hill" in advisor.areas else 0)
    address = st.text_input("Street address (optional)", placeholder="e.g. 1234 Pine St, Seattle, WA",
                            help="Leave empty to use the centre of your area. The address is only used to find "
                                 "the location on the map; it is not stored.")
    room_type = st.selectbox("Room type", advisor.room_types,
                             help="Shared rooms are not supported: there are too few in the data for a reliable price.")
    c1, c2 = st.columns(2)
    guests = c1.number_input("Guests", min_value=1, max_value=16, value=4, step=1)
    bedrooms = c2.number_input("Bedrooms", min_value=0, max_value=10, value=2, step=1,
                               help="0 = studio")
    bathrooms = st.number_input("Bathrooms", min_value=0.0, max_value=10.0, value=1.0, step=0.5)

    with st.expander("More details (optional)"):
        default_type = ("Private room in home" if room_type == "Private room" else "Entire rental unit")
        types = advisor.property_types
        property_type = st.selectbox("Property type", types,
                                     index=types.index(default_type) if default_type in types else 0)
        beds = st.number_input("Beds (0 = same as bedrooms)", min_value=0, max_value=20, value=0, step=1)
        shared_bath = st.checkbox("Bathroom is shared")
        amenities = st.multiselect("Key amenities", list(AMENITIES), format_func=AMENITY_LABELS.get)
        description_words = st.multiselect("Words your title or description uses", list(KEYWORDS),
                                           format_func=WORD_LABELS.get)

    st.header("Hosting history")
    rented = st.radio("Has this home been rented on Airbnb before?", ["No, it's new", "Yes"], horizontal=True)
    history = dict(rating=None, number_of_reviews=0, superhost=False, years_as_host=0,
                   booked_nights_last_year=0, reviews_last_12_months=0,
                   open_nights_next_30=None, open_nights_next_365=None)
    missing = []          # names of history boxes the host has not filled in yet
    if rented == "Yes":
        st.caption("Please fill in every box below. Your price is based on these numbers.")
        no_reviews = st.checkbox("No reviews yet")
        if not no_reviews:
            rating = st.number_input("Overall rating (0 to 5)", 0.0, 5.0, value=None, step=0.01,
                                     placeholder="e.g. 4.85")
            reviews = st.number_input("Number of reviews", 0, 5000, value=None, step=1, placeholder="e.g. 25")
            if rating is None:
                missing.append("overall rating")
            if reviews is None:
                missing.append("number of reviews")
            history["rating"], history["number_of_reviews"] = rating, reviews
        history["superhost"] = st.checkbox("I'm a Superhost")
        years = st.number_input("Years as a host", 0.0, 20.0, value=None, step=0.5, placeholder="e.g. 2")
        nights = st.number_input("Nights booked in the last 12 months", 0, 365, value=None, step=1,
                                 placeholder="0 to 365")
        reviews_12m = st.number_input("Reviews in the last 12 months", 0, 1000, value=None, step=1,
                                      placeholder="e.g. 10")
        for label, value in [("years as a host", years), ("nights booked in the last 12 months", nights),
                             ("reviews in the last 12 months", reviews_12m)]:
            if value is None:
                missing.append(label)
        history["years_as_host"] = years if years is not None else 0
        history["booked_nights_last_year"] = nights if nights is not None else 0
        history["reviews_last_12_months"] = reviews_12m if reviews_12m is not None else 0
        if not st.checkbox("I don't know my open nights", value=True):
            history["open_nights_next_30"] = st.number_input("Open nights in the next 30 days", 0, 30, 10)
            history["open_nights_next_365"] = st.number_input("Open nights in the next 365 days", 0, 365, 200)

    st.header("Your price (optional)")
    check_price = st.checkbox("Check a price I have in mind")
    your_price, season = None, "September"
    if check_price:
        your_price = float(st.number_input("Nightly price ($)", min_value=1, max_value=20000, value=250, step=5))
        season = st.radio("This price is for", ["September", "June"], format_func=SEASON_LABEL.get)

# ---------------------------------------------------------------------------------------------
# Check the inputs, find the location
# ---------------------------------------------------------------------------------------------
st.title("🏠 Seattle Airbnb Pricing Advisor")
if missing:
    st.info("Fill in the hosting history boxes on the left to see your price: "
            + ", ".join(missing) + ". If this home has never been rented, choose \"No, it's new\".")
    st.stop()

use_address = bool(address.strip())
latitude = longitude = None
if use_address:
    try:
        latitude, longitude, address_problem = lookup_address(address.strip())
    except RuntimeError as lookup_error:           # the address service is down: say so, do not call it invalid
        st.error(str(lookup_error))
        st.stop()
    if address_problem:                            # not a valid Seattle address
        st.error(address_problem)
        st.stop()
    centre_lat, centre_lon = advisor.area_centre[area]
    miles_from_centre = ((((latitude - centre_lat) * MILES_PER_DEG_LAT) ** 2 +
                          ((longitude - centre_lon) * MILES_PER_DEG_LON) ** 2)) ** 0.5
    if miles_from_centre > 3:                      # a warning only: the host may have picked the wrong area
        st.warning(f"This address is {miles_from_centre:.1f} miles from the centre of {area}. "
                   "Check that the area is right.")

# ---------------------------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------------------------
result = advisor.suggest_price(
    area=area, room_type=room_type, guests=int(guests), bedrooms=int(bedrooms), bathrooms=float(bathrooms),
    your_price=your_price, season=season, latitude=latitude, longitude=longitude,
    beds=int(beds) or None, property_type=property_type, shared_bath=shared_bath,
    amenities=amenities, description_words=description_words, **history,
)
ranges = result["ranges"]

# ---------------------------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------------------------
st.caption("A nightly price range for your Seattle listing, based on similar homes. "
           "Enter your listing on the left.")

tab_result, tab_method = st.tabs(["Your price", "How it works"])

with tab_result:
    # ---- 1. The headline: price check or suggested ranges
    if result["verdict"] is not None:
        label, gap = result["verdict"]
        low, typical, high = ranges[season]
        season_text = "the regular season (September)" if season == "September" else "summer (June)"
        line = (f"Similar listings in {season_text}: **{money(low)} to {money(high)}**, "
                f"typical **{money(typical)}**.")
        if label == "reasonable":
            st.success(f"✅ **Reasonable.** Your price of {money(your_price)} is inside the range. {line}")
        elif label == "too high":
            st.error(f"⬆️ **Too high.** Your price of {money(your_price)} is {money(gap)} above the top of the "
                     f"range. {line}")
        else:
            st.warning(f"⬇️ **Too low.** Your price of {money(your_price)} is {money(gap)} below the bottom of the "
                       f"range. {line}")
        if label != "reasonable":
            st.caption("About 1 in 5 real Seattle prices falls outside its range, so treat this as a prompt to "
                       "check your price against the similar listings below, not as proof it is wrong.")

    col_reg, col_sum = st.columns(2)
    for col, s in [(col_reg, "September"), (col_sum, "June")]:
        low, typical, high = ranges[s]
        with col.container(border=True):
            st.markdown(f"**{SEASON_LABEL[s]}**")
            st.markdown(f"<span style='font-size:2rem;font-weight:600'>{money(low)} – {money(high)}</span>"
                        f"<span style='color:#666'>&nbsp;per night</span>", unsafe_allow_html=True)
            st.markdown(f"Typical price: **{money(typical)}**")
    st.caption("Based on prices listed by similar Seattle Airbnb listings in June and September 2026. "
               "\"Summer\" means June and \"regular\" means September.")

    # ---- 2. Notes, tips and warnings (Plan risks 3, 4 and 5)
    if result["is_new_host"]:
        premium = advisor.new_listing_premium
        premium_text = (f"Brand-new Seattle listings usually ask about {premium:.0f}% more than this typical price "
                        "and then wait for bookings. " if premium > 0 else "")
        st.info(f"🌱 **New listing tip.** This price uses the new-host model, which only looks at details you know "
                f"before your first guest. {premium_text}Starting at or a little below the typical price "
                f"({money(ranges['September'][1])} in September) helps you get your first reviews. "
                "Check again here after your first bookings and reviews.")
    if area in weak_areas:
        st.warning(f"⚠️ The range is less certain in {area}: fewer real prices fell inside it when we tested the "
                   "model. Compare with the similar listings below.")

    # ---- 3. Range chart
    st.subheader("Your range")
    chart_seasons = [season] if your_price is not None else ["September", "June"]
    chart_df = pd.DataFrame([{"season": SEASON_LABEL[s], "low": ranges[s][0], "typical": ranges[s][1],
                              "high": ranges[s][2]} for s in chart_seasons])
    max_x = max(chart_df["high"].max(), your_price or 0) * 1.12
    base = alt.Chart(chart_df).encode(y=alt.Y("season:N", title=None, sort=list(chart_df["season"]),
                                              axis=alt.Axis(labelFontSize=13, labelLimit=250)))
    tooltip = [alt.Tooltip("season:N", title="Season"), alt.Tooltip("low:Q", title="Low", format="$,.0f"),
               alt.Tooltip("typical:Q", title="Typical", format="$,.0f"),
               alt.Tooltip("high:Q", title="High", format="$,.0f")]
    band = base.mark_bar(height=26, cornerRadius=4, color=RANGE_COLOUR).encode(
        x=alt.X("low:Q", title="Nightly price ($)", scale=alt.Scale(domain=[0, max_x]),
                axis=alt.Axis(format="$,.0f", grid=True, gridOpacity=0.4, tickCount=6)),
        x2="high:Q", tooltip=tooltip)
    dot = base.mark_point(filled=True, size=160, color=TYPICAL_COLOUR, stroke="white", strokeWidth=2).encode(
        x="typical:Q", tooltip=tooltip)
    low_text = base.mark_text(dy=24, align="center", fontSize=13, color="#191919").encode(
        x="low:Q", text=alt.Text("low:Q", format="$,.0f"))
    high_text = base.mark_text(dy=24, align="center", fontSize=13, color="#191919").encode(
        x="high:Q", text=alt.Text("high:Q", format="$,.0f"))
    typ_text = base.transform_calculate(lbl="'typical $' + format(datum.typical, ',.0f')").mark_text(
        dy=-22, fontSize=12, color="#666666").encode(x="typical:Q", text="lbl:N")
    layers = [band, dot, low_text, high_text, typ_text]
    if your_price is not None:
        price_df = pd.DataFrame({"price": [your_price], "label": [f"your price {money(your_price)}"]})
        layers.append(alt.Chart(price_df).mark_rule(color=HOST_COLOUR, strokeWidth=3).encode(
            x="price:Q", tooltip=[alt.Tooltip("price:Q", title="Your price", format="$,.0f")]))
        layers.append(alt.Chart(price_df).mark_text(align="left", dx=6, dy=-30, fontSize=12, color="#191919")
                      .encode(x="price:Q", text="label:N"))
    st.altair_chart(alt.layer(*layers).properties(height=100 + 80 * len(chart_seasons)), width="stretch")
    st.caption("Bar = range that holds about 8 in 10 similar listings · dot = typical price"
               + (" · orange line = your price" if your_price is not None else ""))

    # ---- 4. Top 3 reasons, in plain words
    st.subheader("What affects your price the most")
    for sentence in result["reasons"]:
        st.markdown("- " + sentence)
    st.caption("Each effect is measured against a typical Seattle listing, not against a change to your own listing.")

    # ---- 5. Similar listings (same bedrooms first, price next to the name, distances in miles)
    similar = result["similar"]
    st.subheader("5 similar listings nearby (September prices)")
    if similar.empty:
        st.write("No listings of this room type and size were found within 2 miles.")
    else:
        bedroom_text = (f"{int(bedrooms)} bedroom{'s' if int(bedrooms) != 1 else ''}" if result["bedroom_gap"] == 0
                        else f"{int(bedrooms)} bedrooms (±1 where there were too few)")
        st.caption(f"Same room type, {guests - 1}–{guests + 1} guests, {bedroom_text}, within "
                   f"{result['search_radius_miles']:g} mile{'s' if result['search_radius_miles'] != 1 else ''} "
                   f"of {'your address' if use_address else 'the centre of ' + area}.")
        show = pd.DataFrame({
            "Listing": similar["name"] if "name" in similar else similar["id"],
            "Price / night": similar["price"],
            "Area": similar["area"],
            "Guests": similar["accommodates"].astype(int),
            "Bedrooms": similar["bedrooms"],
            "Bathrooms": similar["bathrooms_text"],
            "Rating": similar["review_scores_rating"],
            "Distance (miles)": similar["miles_away"],
        })
        column_config = {"Listing": st.column_config.TextColumn(width="large"),
                         "Price / night": st.column_config.NumberColumn(format="$%.0f"),
                         "Distance (miles)": st.column_config.NumberColumn(format="%.1f"),
                         "Rating": st.column_config.NumberColumn(format="%.2f"),
                         "Bedrooms": st.column_config.NumberColumn(format="%.0f")}
        if "listing_url" in similar:
            show["Link"] = similar["listing_url"].values
            column_config["Link"] = st.column_config.LinkColumn(display_text="Open")
        st.dataframe(show, hide_index=True, width="stretch", column_config=column_config)

        map_df = pd.concat([
            pd.DataFrame({"lat": similar["latitude"], "lon": similar["longitude"],
                          "color": [TYPICAL_COLOUR] * len(similar), "size": 40}),
            pd.DataFrame({"lat": [result["latitude"]], "lon": [result["longitude"]],
                          "color": [HOST_COLOUR], "size": 60}),
        ])
        st.map(map_df, latitude="lat", longitude="lon", color="color", size="size", zoom=13, height=320)
        st.caption("Orange = your listing (or your area's centre) · blue = similar listings")

    model_name = "new-host model" if result["is_new_host"] else "main model"
    st.caption(f"Model used: {model_name}. Prices are compared on a standard stay: 2 nights, Tuesday check-in, "
               "booked 14 days ahead.")

# ---------------------------------------------------------------------------------------------
# How it works (for judges and teammates)
# ---------------------------------------------------------------------------------------------
with tab_method:
    st.subheader("How the advisor works")
    st.markdown(
        "- **Data:** Inside Airbnb Seattle, two snapshots (June 15 and September 20, 2026), cleaned to active "
        "short-term listings (no hotels, monthly rentals or long-stay quotes).\n"
        "- **Model:** LightGBM on log(price). A 10th and 90th percentile model give the range and a Huber-loss "
        "model gives the typical price. The range is calibrated by room type so about 80% of real prices fall "
        "inside it.\n"
        "- **New hosts:** a second model uses only what a never-rented host knows (38 inputs). It is picked "
        "automatically when there are no reviews and no bookings.\n"
                + ("- **Summer:** regular range × the June/September ratio of the same listings, by room type ("
                   + ", ".join(f"{k} ×{v:.2f}" for k, v in advisor.use_real_ratio.items()
                        if k != "Shared room") + ").\n"
           if advisor.summer_method == "rule" else
           "- **Summer:** the model with the season set to June (ratio by room type only where the model disagrees "
           "with the data).\n")
        + "- **Summer method:** chosen on calibration listings, never on the test set.\n"
        "- **Testing:** 20% of hosts were held out and never used for training or tuning.")

    st.markdown("**Results on test hosts the model never saw**")
    res = pd.DataFrame(meta["results"]).T
    res = res.rename(columns={"coverage": "Coverage (target 80%)", "median width ($)": "Median range width",
                              "MAE ($)": "Typical price error (MAE)", "median % error": "Median % error",
                              "rows": "Test rows"})
    st.dataframe(res.style.format({"Coverage (target 80%)": "{:.0%}", "Median range width": "${:,.0f}",
                                   "Typical price error (MAE)": "${:,.0f}", "Median % error": "{:.0f}%",
                                   "Test rows": "{:,.0f}"}), width="stretch")
    summer = meta["summer_check"]
    method_text = "the ratio rule" if advisor.summer_method == "rule" else "the model"
    st.caption(f"Summer check on {summer['listings_checked']} test listings in both snapshots (reported only; the method "
               f"was chosen on separate calibration listings): ratio rule {summer['rule_median_pct_error']:.1f}% vs "
               f"model {summer['model_median_pct_error']:.1f}% median error. The tool uses {method_text}.")

    st.markdown("**Known limits**")
    st.markdown(
        "- Prices are **listed** prices for one quoted stay, not prices guests paid.\n"
        f"- The range is less certain in {', '.join(weak_areas)}.\n"
        "- Brand-new listings ask more than similar established ones and vary widely, so new hosts get a tip "
        "not to start above the typical price. On real brand-new listings the error is about $150 (vs $82 overall) "
        "and the ranges cover about two thirds of prices, below the 80% target.\n"
        "- Shared rooms are not priced: there are too few in the data for a reliable result.\n"
        "- Only June and September 2026 are covered: no winter, holidays or big events.")
