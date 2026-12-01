"""
export_meta.py  -  OPTIONAL. Only needed if you re-run the Jupyter notebook.

The notebook saves car_price_model.pkl and model_results.json. This script turns them
into meta.json, which the app reads (car list, scores, model numbers).
If you do not use the notebook, ignore this file and use `python train_model.py` instead.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from carlist import CARS

BASE = Path(__file__).resolve().parent
model = joblib.load(BASE / "car_price_model.pkl")
ridge = model.named_steps["model"]
scaler = model.named_steps["prep"].named_transformers_["scale"]
res = json.load(open(BASE / "model_results.json"))

df = pd.read_csv(BASE / "car_data.csv").drop_duplicates()
df = df[df.Car_Name.isin(CARS) & (df.Present_Price < 50)]
cars = [{"n": CARS[n][1], "b": CARS[n][0], "p": round(float(g.Present_Price.median()), 2), "c": int(len(g))} for n, g in df.groupby("Car_Name")]
cars.sort(key=lambda c: (c["b"], c["n"]))

meta = {"cars": cars, "results": res["results"], "sigma": res["sigma"], "best": res["best"], "scatter": res["scatter"],
        "sklearn": sklearn.__version__,
        "lin": {"b": float(ridge.intercept_), "w": ridge.coef_.tolist(), "mu": scaler.mean_.tolist(), "sd": scaler.scale_.tolist()}}
json.dump(meta, open(BASE / "meta.json", "w"))
print("meta.json updated:", len(cars), "cars")
