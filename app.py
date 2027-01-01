"""Run with:  streamlit run app.py"""
import pickle
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
with open(ROOT / "models" / "linear_regression_model.pkl", "rb") as f:
    model = pickle.load(f)
df = pd.read_csv(ROOT / "data" / "california_housing.csv")

st.title("California House Price Predictor")
st.caption("Linear Regression on 1990 census block groups. An educational demo, not a real valuation.")

values = {}
for col in df.columns.drop("MedHouseVal"):
    values[col] = st.number_input(col, float(df[col].min()), float(df[col].max()),
                                  float(df[col].median()), format="%.4f")
if st.button("Predict"):
    pred = model.predict(pd.DataFrame([values]))[0]
    pred = min(max(pred, 0.15), 5.0)  # keep within the range seen in the data
    st.success(f"Estimated median house value: ${pred * 100_000:,.0f}")
