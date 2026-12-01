# 🚗 Used Car Price Predictor

A machine learning web app that tells you **what an Indian used car is worth today, what it will be worth in 1, 2 and 3 years**, and lets you download the result as a **PDF report**.

Built with Python, scikit-learn and Streamlit. Trained on about 200 Indian cars (CarDekho data).

| What you get | Details |
|---|---|
| 💰 Resale price | Estimated price plus a likely range, shown in rupees |
| 📈 Future value | Value after 1, 2 and 3 years (graph and table) |
| 📊 Model dashboard | R², MAE, RMSE and 5-fold cross-validation for 4 models |
| 📄 PDF report | Car details, price, forecast, analysis, model scores, car photo |
| 📷 Photo upload | Your car photo goes into the PDF report |

---

## 1. Quick start (3 steps, no coding needed)

**Step 1. Install Python (one time only).**
Download Python 3.9 or newer from <https://www.python.org/downloads/> and install it.
On Windows, tick **"Add Python to PATH"** on the first screen of the installer.
(Check it worked: open a terminal and type `python --version`.)

**Step 2. Unzip the project.**
Right-click the zip file and choose *Extract All* (Windows) or double-click it (Mac). You get a folder called `used-car-price-predictor`.

**Step 3. Start the app.**

| Your computer | What to do |
|---|---|
| **Windows** | Open the folder and **double-click `run.bat`** |
| **Mac / Linux** | Open a terminal in the folder and type: `bash run.sh` |

The first run installs the libraries by itself (1 to 3 minutes, needs internet). After that your browser opens the app at **http://localhost:8501**. Later runs start in a few seconds.
To stop the app, close the terminal window (or press `Ctrl + C`).

> If the browser does not open by itself, open it yourself and go to `http://localhost:8501`.

### Prefer to type the commands yourself?
```bash
cd used-car-price-predictor
python -m venv venv
# Windows:   venv\Scripts\activate        Mac/Linux:   source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 2. How to use the app

1. **Pick the car** (Maruti, Hyundai, Honda or Toyota models). Its typical new price is filled in. Change it to your car's real new price (type it in rupees, for example `1200000`).
2. Enter the **kilometres driven**, **age**, **fuel**, **transmission**, **seller type**, **previous owners** and **condition**.
3. Open the tabs:
   - **💰 Price**: estimated resale price, range, "strong/fair/low resale value" label, and two graphs (price vs age, price vs kilometres).
   - **📈 Future Value**: value today, +1, +2 and +3 years. Use the slider for how many km the car runs per year.
   - **📊 Model Performance**: how accurate the model is (scores, comparison of 4 models, actual vs predicted chart).
   - **📄 Report & Photo**: upload a car photo and download the PDF report. A finished example is in `sample_report.pdf`.

---

## 3. How it works (the simple explanation)

```
 car_data.csv ──► clean the data ──► build features ──► train 4 models ──► keep the best one
   (train_model.py)                                                    │
                                                                       ▼
                                                           car_price_model.pkl  (the saved model)
                                                                       │
 You fill the form in the app ──► same features ──► model predicts the RESALE RATIO
                                                                       │
        resale price  =  ratio  ×  new price  ×  condition factor  ──► shown on screen + PDF
        future value  =  the same thing, with the car 1/2/3 years older and more km driven
```

### The data
The dataset (`car_data.csv`) has one row per used car: model name, year, selling price, new (showroom) price, kilometres driven, fuel, seller type, transmission and number of owners.
It was collected in **2018**, and it also contained bikes, so cleaning does this:
- remove duplicate rows
- keep only **cars** (bikes and scooters are removed)
- remove one extreme **outlier** (a 92-lakh Land Cruiser, far above every other car)

That leaves about **197 cars**.

### The features (what the model looks at)
| Feature | Meaning |
|---|---|
| `Brand` | Maruti, Hyundai, Honda or Toyota (taken from the car name) |
| `Fuel_Type`, `Seller_Type`, `Transmission` | Petrol/Diesel/CNG, Dealer/Individual, Manual/Automatic |
| `Owner` | Number of previous owners |
| `Kms_Driven` | Kilometres driven |
| `Car_Age` | `2018 - Year` (the data is from 2018, so age is "how old the car was when listed") |
| `Log_Price` | The logarithm of the new price |

### The key idea: predict the *resale ratio*, not the price
Instead of asking "what is the price?", the model answers **"what fraction of the new price will this car sell for?"** (for example 0.65 means 65%).
Then: `price = ratio × new price`.

Why? A 3-lakh Alto and a 30-lakh Fortuner lose value at a similar *percentage* each year. Predicting the percentage works for every price range, even with a small dataset. Predicting the rupee price directly made the model wrong for new and expensive cars, which is what we fixed.

### The models and the scores
Four models are trained on the same data and compared with a **test set** (20% of the cars the model never saw) and **5-fold cross-validation** (5 different splits, to avoid one lucky split):

| Model | R² | MAE | RMSE | CV R² |
|---|---|---|---|---|
| **Linear Regression (Ridge)** ✅ | **0.941** | ₹70,600 | ₹88,500 | 0.951 ± 0.021 |
| Random Forest | 0.895 | ₹88,000 | ₹1,17,900 | 0.940 ± 0.032 |
| Random Forest + Rules | 0.891 | ₹91,700 | ₹1,20,400 | 0.942 ± 0.034 |
| Decision Tree | 0.883 | ₹89,000 | ₹1,24,600 | 0.916 ± 0.039 |

- **R²**: how much of the price variation the model explains (1.0 is perfect).
- **MAE**: the average mistake in rupees. **RMSE**: like MAE but punishes big mistakes more.
- The simple **Linear Regression (Ridge)** won: with only ~200 cars, a simple model beats a complex one, and it is easy to explain (age and kilometres lower the price, which matches the real market).

### How each number on screen is calculated
- **Resale price** = `exp(model output) × new price × condition factor`.
- **Price range** = price × `e^(±0.6745 × σ)`, where σ is the model's typical error measured in cross-validation. It covers the middle 50% of cases.
- **Future value** = the same model asked again with `age + 1, 2, 3` and `kilometres + (km per year × years)`. It assumes the new-car price stays the same (inflation is not included).
- **Condition** (Excellent +5%, Good 0%, Average −8%, Poor −20%) is a **simple rule on top of the model**. The dataset has no condition column, so the model did not learn it.
- **Resale value label**: 65% or more of the new price = strong, 45% to 65% = fair, below 45% = low.

### The PDF report and the photo
`report.py` builds the PDF with the **reportlab** library and draws the forecast chart with **matplotlib**. The photo you upload is simply placed in the report. (Detecting damage from the photo is future scope, it needs a computer-vision model.)

---

## 4. What is in the folder

| File | What it does |
|---|---|
| `run.bat` / `run.sh` | One-click launchers (Windows / Mac and Linux) |
| `app.py` | **The web app.** Start reading here. The top comment explains the 4 important pieces |
| `train_model.py` | Cleans the data, trains the models, saves the best one. Read this to see the machine learning |
| `report.py` | Builds the PDF report |
| `carlist.py` | The list of Indian cars, with their brands |
| `car_data.csv` | The dataset |
| `car_price_model.pkl`, `meta.json` | The saved model and the information the app needs (created by `train_model.py`) |
| `used_car_price_predictor.ipynb` | The full step-by-step project notebook with graphs (EDA, models, comparison) |
| `export_meta.py` | Only needed if you re-run the notebook (see below) |
| `car_price_ui.html` | A browser-only preview of the UI (needs internet for the charts, no install) |
| `sample_report.pdf` | An example of the PDF report |
| `VIVA_QA.md` | 20 viva questions and answers about this project |
| `requirements.txt` | The Python libraries the app needs |

**Where is the important code?**
- `app.py` → `lakh_price()` (asks the model for a price) and `val()` (adds the condition rule). Everything on screen comes from these two.
- `train_model.py` → `load_data()` (cleaning and features), `train()` (models, scores, saving).
- `report.py` → `make_pdf()`.

---

## 5. Optional: retrain the model or use the notebook

- **Retrain:** `python train_model.py` (prints the scores and saves a fresh model, ~10 seconds).
- **Notebook** (graphs and explanations for each step):
  ```bash
  pip install -r requirements-notebook.txt
  jupyter notebook used_car_price_predictor.ipynb
  ```
  Open it from inside the project folder. After running it, run `python export_meta.py` so the app picks up the new model.

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised (Windows) | Reinstall Python and tick **"Add Python to PATH"**, then double-click `run.bat` again |
| `python3: command not found` (Mac/Linux) | Install Python 3 from python.org (Ubuntu: `sudo apt install python3 python3-venv`) |
| Install fails or is very slow | Check your internet connection and run the launcher again (it continues where it stopped) |
| The browser does not open | Go to <http://localhost:8501> yourself |
| "Port 8501 is already in use" | Close the old window, or run `python -m streamlit run app.py --server.port 8502` |
| First start says "preparing the model" | Normal. It trains the model once on your computer (about 10 seconds) because your scikit-learn version differs |
| Changed something and it looks broken | Delete the `venv` folder and run the launcher again for a clean install |

---

## 7. Limitations (please read)
- The data is **small (about 200 cars) and from 2018**, so prices are **estimates**, not market quotes. Only 4 brands are covered.
- **Condition** is a rule, not learned from data.
- **Future value** does not include inflation or changes in the new-car price.
- **Photo upload** only goes into the report. Damage detection is future scope.
- Improving it: use fresher and larger data, add city and variant, and add a computer-vision model for damage detection.

## 8. Tech stack
Python · pandas · NumPy · scikit-learn · Streamlit · Altair · matplotlib · reportlab · Pillow · joblib
