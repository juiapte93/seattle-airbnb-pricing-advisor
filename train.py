"""
Train the Seattle Airbnb Pricing Advisor and save the model bundle the app uses.

Run once (on your laptop or in Google Colab) with the two Inside Airbnb files:

    python train.py --june june_listings.csv --sep sep_listings.csv

It runs notebook Steps 1 to 9 and writes the model/ folder (6 LightGBM text files, meta.json and
september_listings.csv). Commit the model/ folder to GitHub; the Streamlit app loads it.
The printed test-host results should match the notebook (about $82 MAE, 78% coverage, $190 width).
"""
import argparse

from advisor_core import train_and_save, MODEL_DIR

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--june", default="data/june_listings.csv", help="June 15 2026 detailed listings CSV")
    parser.add_argument("--sep", default="data/sep_listings.csv", help="September 20 2026 detailed listings CSV")
    parser.add_argument("--out", default=MODEL_DIR, help="folder to save the model bundle (default: model/)")
    args = parser.parse_args()
    train_and_save(args.june, args.sep, args.out)
