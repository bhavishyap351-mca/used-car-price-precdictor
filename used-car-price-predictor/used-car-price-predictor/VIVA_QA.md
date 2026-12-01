# Viva Q&A: Used Car Price Predictor

**1. What is your project about?**
A machine learning model that predicts the resale price of an Indian used car and its value over the next 1–3 years.

**2. Why is it regression and not classification?**
The price is a continuous number, not a category.

**3. Which dataset did you use?**
The CarDekho used car dataset (2018). It also had bikes, so I kept only Indian cars (about 200 rows: Maruti, Hyundai, Honda, Toyota). The target is `Selling_Price`.

**4. How did you clean the data?**
I removed duplicates, removed bikes, removed one outlier (Toyota Land Cruiser, 92.6 lakh) and checked for missing values (there were none).

**5. What is an outlier and why did you remove it?**
A data point very different from the rest. With a single example at that price the model cannot learn a pattern, and it hurts the other predictions.

**6. What feature engineering did you do?**
`Car_Age = 2018 - Year`, `Brand` (instead of the car name, which is different for almost every row), `Log_Price`, and the target `Resale_Ratio`.

**7. What is the resale ratio and why did you use it?**
Resale price divided by new price (0.65 means 65%). Predicting the price directly was inaccurate for new and expensive cars because the data was small. Predicting the ratio and multiplying it by the new price works for every price range.

**8. Why the log?**
It keeps the ratio positive and treats cheap and expensive cars equally.

**9. Why One-Hot Encoding and StandardScaler?**
Models understand only numbers. One-Hot turns text such as Fuel or Brand into 0/1 columns, and StandardScaler puts numeric columns on the same scale.

**10. Why a train-test split?**
The model learns on 80% of the data and is tested on the unseen 20%, so we know it did not just memorise the data.

**11. Which models did you try?**
Linear Regression (Ridge), Decision Tree, Random Forest, and Random Forest with common-sense rules.

**12. Which model is best and why?**
Linear Regression (Ridge). The dataset is small and the relationship between age, mileage and resale ratio is close to linear, so the simple model beat the more complex Random Forest. It is also easy to explain: every feature has one coefficient.

**13. What is cross-validation?**
The data is split into 5 parts and the model is tested 5 times, each time on a different part. This avoids being fooled by one lucky split. CV R² of 0.951 ± 0.021 means the model is stable.

**14. What do R², MAE and RMSE mean?**
R² is the share of the price variation the model explains (0.94 means 94%). MAE is the average error (about ₹70,600). RMSE is like MAE but punishes big errors more.

**15. How is the future value (1–3 years) calculated?**
The same model is run again with the age increased by 1, 2 and 3 years and the kilometres increased by about 10,000 per year. It assumes the new-car price does not change.

**16. How is the price range calculated?**
From the model's typical cross-validation error (sigma): prediction × e^(±0.6745 × sigma) gives a 50% range.

**17. How is the condition handled?**
The dataset has no condition column, so it is a simple rule on top of the model (Excellent +5%, Average −8%, Poor −20%). The model did not learn it.

**18. What does the photo upload do?**
For now the photo is added to the PDF report. Future scope: detect damage with a computer vision model (CNN) and set the condition automatically.

**19. What are the limitations?**
Small and old dataset (about 200 cars from 2018), no condition, variant or city information, and no inflation in the future values.

**20. How is it deployed?**
The trained model is saved with `joblib` and loaded by a Streamlit app that gives live predictions and the PDF report.
