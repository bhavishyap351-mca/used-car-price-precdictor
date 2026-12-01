"""
app.py  -  the Streamlit web app.   Start it with:   streamlit run app.py

How the app works (read these 4 pieces of code first):
  1. load()        loads the trained model (or trains it automatically on the first run).
  2. lakh_price()  asks the model for the RESALE RATIO and multiplies it by the new price.
  3. val()         = lakh_price() x the condition factor. Every number on screen comes from it.
  4. Future value  = val() again with age + 1/2/3 years and more kilometres.
The PDF report is built in report.py. Training happens in train_model.py.
"""
import json
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

from report import make_pdf

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗", layout="centered")


@st.cache_resource
def load():
    """Load the saved model. If it is missing, or was saved with a different scikit-learn
    version than the one installed here, train a fresh one (takes ~10 seconds, only once)."""
    try:
        meta = json.loads((BASE / "meta.json").read_text())
        if meta.get("sklearn") != sklearn.__version__:
            raise RuntimeError("scikit-learn version changed")
        return joblib.load(BASE / "car_price_model.pkl"), meta
    except Exception:
        from train_model import train
        with st.spinner("First run: preparing the model (about 10 seconds)..."):
            return train()


model, meta = load()
cars = {c["n"]: c for c in meta["cars"]}   # car name -> {brand, typical new price, ...}
SIGMA = meta["sigma"]                      # the model's typical error, used for the price range
# Condition is NOT in the dataset, so it is a simple rule applied on top of the model's price.
COND = {"Excellent": 1.05, "Good": 1.0, "Average": 0.92, "Poor": 0.80}

def inr(n):
    """Format a number the Indian way: 533000 -> ₹5,33,000"""
    s = str(int(round(n)))
    if len(s) > 3:
        s = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", s[:-3]) + "," + s[-3:]
    return "₹" + s

def lakh_price(brand, new_lakh, kms, owner, age, fuel, trans, seller):
    """IMPORTANT: the model predicts the RESALE RATIO (what fraction of the new price the car sells for).
    The model works on the log scale, so we take exp() and multiply by the new price.  Result is in lakhs."""
    X = pd.DataFrame([{"Brand": brand, "Fuel_Type": fuel, "Seller_Type": seller, "Transmission": trans,
                       # Log_Price is clipped to 2-36 lakh, the price range the model was trained on
                       "Log_Price": np.log(min(max(new_lakh, 2.0), 36.0)),
                       "Kms_Driven": kms, "Owner": owner, "Car_Age": age}])
    return float(np.exp(model.predict(X)[0]) * new_lakh)

st.markdown("""
<style>
.block-container{padding-top:1.5rem;max-width:860px}
.hero{position:relative;overflow:hidden;background:linear-gradient(135deg,#4f46e5 0%,#7c3aed 45%,#14b8a6 100%);color:#fff;padding:28px 26px;border-radius:22px;margin-bottom:18px;box-shadow:0 12px 30px #4f46e540}
.hero h1{margin:0;font-size:2rem;line-height:1.15;color:#fff;font-weight:800}
.hero p{margin:8px 0 14px;opacity:.93;font-size:1.02rem;max-width:560px}
.hero .car{position:absolute;right:18px;bottom:-6px;font-size:5.5rem;opacity:.22}
.pill{display:inline-block;background:#ffffff2b;border:1px solid #ffffff40;padding:3px 12px;border-radius:99px;font-size:.78rem;margin-right:6px}
.res{background:linear-gradient(135deg,#4f46e514,#14b8a62a);border:1px solid #6366f155;border-radius:20px;padding:22px;text-align:center}
.res .lbl{font-size:.85rem;letter-spacing:.08em;text-transform:uppercase;opacity:.7;font-weight:600}
.res .big{font-size:3.1rem;font-weight:800;line-height:1.15;background:linear-gradient(90deg,#4f46e5,#14b8a6);-webkit-background-clip:text;color:transparent}
.res .rng{opacity:.8}
.badge{display:inline-block;margin-top:10px;padding:4px 14px;border-radius:99px;font-size:.8rem;font-weight:700}
.bar{height:12px;border-radius:99px;background:linear-gradient(90deg,#ef4444,#f59e0b,#22c55e);position:relative;margin:18px 6px 4px}
.bar i{position:absolute;top:-5px;width:6px;height:22px;border-radius:4px;background:#111;border:2px solid #fff;transform:translateX(-50%)}
.barl{display:flex;justify-content:space-between;font-size:.72rem;opacity:.65;margin:0 6px}
div[data-testid="stMetric"]{background:#6366f10f;border:1px solid #6366f126;border-radius:14px;padding:12px 14px}
h2,h3{font-weight:800!important}
.stTabs [data-baseweb="tab"]{font-weight:600}
</style>
<div class="hero"><div class="car">🚗</div><h1>What is your used car really worth?</h1>
<p>Enter your car's details to get an AI-estimated resale price, its value over the next 3 years, and a downloadable PDF report.</p>
<span class="pill">Machine Learning</span><span class="pill">Indian cars</span><span class="pill">R² 0.94</span></div>
""", unsafe_allow_html=True)

# ---------------- Inputs: the form on the page ----------------
with st.container(border=True):
    st.subheader("🔧 Car details")
    name = st.selectbox("Car", list(cars), index=list(cars).index("Honda City"))
    car = cars[name]
    c1, c2 = st.columns(2)
    with c1:
        pp = st.number_input("New car price (₹)", 50000, 10000000, int(car["p"] * 1e5 // 1000 * 1000), 10000, key=f"pp_{name}")
        st.caption(f"= {inr(pp)}")
    with c2:
        kms = st.number_input("Kilometres driven", 500, 500000, 35000, 1000)
        st.caption(f"= {kms:,} km")
    age = st.slider("Car age (years)", 0, 15, 4)
    c3, c4 = st.columns(2)
    with c3:
        fuel = st.radio("Fuel", ["Petrol", "Diesel", "CNG"], horizontal=True)
        trans = st.radio("Transmission", ["Manual", "Automatic"], horizontal=True)
    with c4:
        seller = st.radio("Seller", ["Dealer", "Individual"], horizontal=True)
        owner = st.radio("Previous owners", [0, 1, 2, 3], horizontal=True)
    cond = st.select_slider("Car condition", list(COND), value="Good")
    st.caption("Condition is not in the training data, so it is applied as a simple rule: Excellent +5%, Average −8%, Poor −20%.")

f, newl = COND[cond], pp / 1e5
# Price range: the model is typically off by SIGMA (log scale). x e^(+-0.6745 sigma) covers the middle 50% of cases.
LO, HI = np.exp(-0.6745 * SIGMA), np.exp(0.6745 * SIGMA)
def val(a=age, k=kms):
    """Estimated value in lakhs for a given age (a) and kilometres (k), including the condition rule."""
    return lakh_price(car["b"], newl, k, owner, a, fuel, trans, seller) * f
now = val()
rnd = lambda lakh: round(lakh * 1e5 / 1000) * 1000

tab1, tab2, tab3, tab4 = st.tabs(["💰 Price", "📈 Future Value", "📊 Model Performance", "📄 Report & Photo"])

# ---------------- Tab 1: Price ----------------
with tab1:
    pct = now / newl
    badge = ("Strong resale value", "#16a34a22", "#15803d") if pct >= 0.65 else ("Fair resale value", "#f59e0b22", "#b45309") if pct >= 0.45 else ("Low resale value", "#ef444422", "#b91c1c")
    st.markdown(f"""<div class="res"><div class="lbl">Estimated resale price</div><div class="big">{inr(rnd(now))}</div>
    <div class="rng">Likely range: {inr(rnd(now * LO))} to {inr(rnd(now * HI))}</div>
    <span class="badge" style="background:{badge[1]};color:{badge[2]}">{badge[0]}</span>
    <div class="bar"><i style="left:{min(max(pct, 0.02), 0.98) * 100:.0f}%"></i></div><div class="barl"><span>0%</span><span>100% of new price</span></div></div>""", unsafe_allow_html=True)
    st.write("")
    m1, m2, m3 = st.columns(3)
    m1.metric("Of the new price", f"{pct * 100:.0f}%")
    m2.metric("Value lost so far", inr(max(pp - rnd(now), 0)))
    m3.metric("Car age", f"{age} yrs")

    def curve(title, xs, xlab, fn):
        d = pd.DataFrame({xlab: xs, "Price (₹)": [fn(x) * 1e5 for x in xs]})
        st.markdown(f"**{title}**")
        st.altair_chart(alt.Chart(d).mark_area(line={"color": "#4f46e5"}, color="#4f46e533", interpolate="monotone")
                        .encode(x=f"{xlab}:Q", y="Price (₹):Q"))
    curve("📉 How price falls as the car gets older", list(range(16)), "Age (years)", lambda a: val(a=a))
    curve("🛣️ How price changes with kilometres driven", list(range(500, 160000, 10000)), "Kilometres driven", lambda k: val(k=k))

# ---------------- Tab 2: Future value ----------------
with tab2:
    yearly = st.slider("How many km will the car run each year?", 3000, 30000, 10000, 1000)
    # Future value: ask the SAME model again, but with the car 1, 2 and 3 years older and with more kilometres.
    rows = []
    for n in range(4):
        v = val(a=min(age + n, 15), k=kms + n * yearly)
        rows.append({"When": "Today" if n == 0 else f"+{n} year" + ("s" if n > 1 else ""), "n": n, "Value": v * 1e5, "Low": v * LO * 1e5, "High": v * HI * 1e5})
    fut = pd.DataFrame(rows)
    fut["Label"] = fut["Value"].map(inr)
    xs_ = alt.X("When:N", sort=list(fut["When"]), title=None)
    chart = (alt.Chart(fut).mark_area(opacity=0.22, color="#14b8a6").encode(x=xs_, y="Low:Q", y2="High:Q")
             + alt.Chart(fut).mark_line(color="#4f46e5", strokeWidth=3, point=alt.OverlayMarkDef(size=110, color="#4f46e5")).encode(x=xs_, y=alt.Y("Value:Q", title="Estimated value (₹)"))
             + alt.Chart(fut).mark_text(dy=-18, fontWeight="bold").encode(x=xs_, y="Value:Q", text="Label:N"))
    st.markdown("**📈 Estimated value over the next 1, 2 and 3 years**")
    st.altair_chart(chart)
    tbl = pd.DataFrame({"When": fut["When"], "Estimated value": fut["Value"].map(inr),
                        "Range": [f"{inr(l)} - {inr(h)}" for l, h in zip(fut["Low"], fut["High"])],
                        "% of new price": (fut["Value"] / pp * 100).round(0).astype(int).astype(str) + "%"})
    st.dataframe(tbl, hide_index=True)
    st.caption("Assumes the car stays in the same condition and that the new-car price does not change (inflation is not included). The green band is the model's typical error.")

# ---------------- Tab 3: Dashboard ----------------
res = pd.DataFrame(meta["results"])
best = res.iloc[0]
with tab3:
    st.markdown(f"**🏆 Best model: {meta['best']}**")
    a, b, c, d = st.columns(4)
    a.metric("R² score", f"{best['R2 Score']:.3f}")
    b.metric("MAE", f"₹{best['MAE (lakhs)'] * 1e5:,.0f}")
    c.metric("RMSE", f"₹{best['RMSE (lakhs)'] * 1e5:,.0f}")
    d.metric("CV R²", f"{best['CV R2 (mean)']:.3f}", f"±{best['CV R2 (std)']:.3f}", delta_color="off")
    st.caption("MAE and RMSE show how many rupees the model is off on average. CV R² is the average over 5 different data splits (a small ± means the model is stable).")
    st.markdown("**All models compared**")
    st.dataframe(res.rename(columns={"MAE (lakhs)": "MAE (lakh ₹)", "RMSE (lakhs)": "RMSE (lakh ₹)"}), hide_index=True)
    long = res.melt("Model", ["R2 Score", "CV R2 (mean)"], var_name="Metric", value_name="R²")
    st.altair_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Model:N", sort=list(res["Model"]), title=None), x=alt.X("R²:Q", scale=alt.Scale(domain=[0.5, 1])),
        yOffset="Metric:N", color=alt.Color("Metric:N", scale=alt.Scale(range=["#4f46e5", "#14b8a6"]))))
    sc = pd.DataFrame(meta["scatter"], columns=["Actual", "Predicted"])
    mx = float(sc.max().max())
    st.markdown("**Actual vs predicted price (test data).** The closer the points are to the line, the better.")
    st.altair_chart(alt.Chart(sc).mark_circle(size=70, opacity=0.7, color="#4f46e5").encode(
        x=alt.X("Actual:Q", title="Actual (lakh ₹)"), y=alt.Y("Predicted:Q", title="Predicted (lakh ₹)"))
        + alt.Chart(pd.DataFrame({"x": [0, mx], "y": [0, mx]})).mark_line(color="red", strokeDash=[5, 5]).encode(x="x:Q", y="y:Q"))

# ---------------- Tab 4: Photo upload + PDF report (PDF code is in report.py) ----------------
with tab4:
    st.markdown("**📷 Upload a photo of the car**")
    up = st.file_uploader("JPG / PNG", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    photo = up.getvalue() if up else None
    if photo:
        st.image(photo, caption="Uploaded car photo", width=380)
    st.caption("For now the photo is only added to the report. Future scope: detect damage from the image (computer vision) and set the condition automatically.")
    d1 = (1 - val(a=min(age + 1, 15)) / now) * 100
    dk = (1 - val(k=kms + 10000) / now) * 100
    ctx = dict(name=name, pp=pp, age=age, kms=kms, fuel=fuel, trans=trans, seller=seller, owner=owner, cond=cond,
               now=now, newl=newl, rows=rows, LO=LO, HI=HI, meta=meta, d1=d1, dk=dk)
    st.markdown("**📄 PDF report**")
    st.download_button("📄 Download PDF report", data=make_pdf(ctx, photo), file_name=f"car_price_report_{name.replace(' ', '_')}.pdf", mime="application/pdf")
