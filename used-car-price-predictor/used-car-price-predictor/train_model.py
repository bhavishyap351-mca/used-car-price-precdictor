"""
train_model.py  -  trains the price model from car_data.csv and saves everything the app needs.

Run it with:   python train_model.py
(The app also calls it automatically the first time if no saved model is found.)

What it does, step by step:
  1. Load the CarDekho dataset and clean it (duplicates, bikes, one extreme outlier).
  2. Create features (Brand, Car_Age, Log_Price) and the target (Resale_Ratio).
  3. Train 4 models and score each one on a test set + 5-fold cross-validation.
  4. Keep the best model (Linear Regression / Ridge) and save it as car_price_model.pkl.
  5. Save model_results.json and meta.json (car list, scores, model numbers) for the app.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from carlist import CARS  # maps dataset car names -> (Brand, display name)

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "car_data.csv"
MODEL_FILE = BASE / "car_price_model.pkl"
META_FILE = BASE / "meta.json"

# The columns the model uses. The order and categories are fixed on purpose,
# so the app can always build the exact same input.
CAT_COLS = ["Brand", "Fuel_Type", "Seller_Type", "Transmission"]
NUM_COLS = ["Log_Price", "Kms_Driven", "Owner", "Car_Age"]
CATEGORIES = [["Honda", "Hyundai", "Maruti", "Toyota"], ["CNG", "Diesel", "Petrol"],
              ["Dealer", "Individual"], ["Automatic", "Manual"]]
DATASET_YEAR = 2018  # the dataset was collected in 2018, so age = 2018 - Year


def load_data():
    """Load and clean the dataset, then add the features and the target."""
    df = pd.read_csv(DATA_FILE).drop_duplicates()
    df = df[df.Car_Name.isin(CARS)]           # keep only cars (the file also has bikes)
    df = df[df.Present_Price < 50]            # drop the single 92-lakh Land Cruiser outlier
    df = df.reset_index(drop=True)
    df["Brand"] = df.Car_Name.map(lambda n: CARS[n][0])
    df["Car_Age"] = DATASET_YEAR - df["Year"]
    df["Log_Price"] = np.log(df["Present_Price"])
    # TARGET: what fraction of the new price the car sells for (0.65 = 65%)
    df["Resale_Ratio"] = df["Selling_Price"] / df["Present_Price"]
    return df


def make_preprocess():
    """Text columns -> 0/1 columns (One-Hot). Number columns -> same scale (StandardScaler)."""
    return ColumnTransformer([
        ("onehot", OneHotEncoder(categories=CATEGORIES), CAT_COLS),
        ("scale", StandardScaler(), NUM_COLS),
    ])


def build(model):
    return Pipeline([("prep", make_preprocess()), ("model", model)])


def train(verbose=False):
    """Train all models, save the best one, return (best_model, meta)."""
    df = load_data()
    X = df[CAT_COLS + NUM_COLS]
    y = np.log(df["Resale_Ratio"])  # log keeps the ratio positive

    # Common-sense rules for the "Random Forest + Rules" model:
    # 11 one-hot columns (no rule), Log_Price (no rule), then Kms, Owner, Age (-1 = price may only go down).
    rules = [0] * 11 + [0, -1, -1, -1]
    models = {
        "Linear Regression (Ridge)": lambda: Ridge(alpha=1.0),
        "Decision Tree": lambda: DecisionTreeRegressor(min_samples_leaf=3, random_state=42),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42),
        "Random Forest + Rules": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, monotonic_cst=rules),
    }

    def price_metrics(pipe, idx):
        """Turn the predicted ratio back into a price (lakhs) and score it."""
        pred = np.exp(pipe.predict(X.loc[idx])) * df.loc[idx, "Present_Price"]
        true = df.loc[idx, "Selling_Price"]
        return r2_score(true, pred), mean_absolute_error(true, pred), float(np.sqrt(mean_squared_error(true, pred)))

    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)  # 80% train / 20% test
    results, trained = [], {}
    for name, make in models.items():
        pipe = build(make()).fit(X.loc[train_idx], y.loc[train_idx])
        r2, mae, rmse = price_metrics(pipe, test_idx)
        folds = [price_metrics(build(make()).fit(X.iloc[a], y.iloc[a]), df.index[b])[0]          # 5-fold cross-validation
                 for a, b in KFold(5, shuffle=True, random_state=42).split(df)]
        results.append({"Model": name, "R2 Score": round(r2, 3), "MAE (lakhs)": round(mae, 3), "RMSE (lakhs)": round(rmse, 3),
                        "CV R2 (mean)": round(float(np.mean(folds)), 3), "CV R2 (std)": round(float(np.std(folds)), 3)})
        trained[name] = pipe
        if verbose:
            print(f"{name:28s} R2={r2:.3f}  MAE={mae:.3f}  CV R2={np.mean(folds):.3f}")

    results.sort(key=lambda r: -r["R2 Score"])
    best_name = results[0]["Model"]

    # sigma = the model's typical error (log scale). The app uses it to draw the price RANGE.
    cv_pred = cross_val_predict(build(models[best_name]()), X, y, cv=KFold(5, shuffle=True, random_state=42))
    sigma = float(np.std(y - cv_pred))

    best_model = build(models[best_name]()).fit(X, y)  # final model: trained on ALL the data
    test_pred = np.exp(trained[best_name].predict(X.loc[test_idx])) * df.loc[test_idx, "Present_Price"]
    test_true = df.loc[test_idx, "Selling_Price"]

    cars = [{"n": CARS[n][1], "b": CARS[n][0], "p": round(float(g.Present_Price.median()), 2), "c": int(len(g))}
            for n, g in df.groupby("Car_Name")]
    cars.sort(key=lambda c: (c["b"], c["n"]))
    meta = {"cars": cars, "results": results, "sigma": sigma, "best": best_name, "sklearn": sklearn.__version__,
            "scatter": [[round(float(a), 2), round(float(b), 2)] for a, b in zip(test_true, test_pred)]}
    if best_name.startswith("Linear"):  # the numbers the browser preview (car_price_ui.html) needs
        sc = best_model.named_steps["prep"].named_transformers_["scale"]
        ridge = best_model.named_steps["model"]
        meta["lin"] = {"b": float(ridge.intercept_), "w": ridge.coef_.tolist(), "mu": sc.mean_.tolist(), "sd": sc.scale_.tolist()}

    try:  # saving can fail on a read-only folder; the app still works from memory
        joblib.dump(best_model, MODEL_FILE)
        META_FILE.write_text(json.dumps(meta))
    except OSError:
        pass
    return best_model, meta


if __name__ == "__main__":
    train(verbose=True)
    print("\nDone. Saved car_price_model.pkl and meta.json")
