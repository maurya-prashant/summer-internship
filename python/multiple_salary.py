import pandas as pd
from sklearn.linear_model import LinearRegression

import numpy as np
import streamlit as st
import csv

#slider

st.set_page_config(
    page_title="Prediction Data",
    page_icon="@",
    layout="wide"
)


df=pd.read_csv("multiple_salary.csv")

X = df[["Age", "Education_Level", "Experience"]]
y = df["Salary"]

model = LinearRegression()
model.fit(X, y)

age = st.number_input("Age", 18, 60)
education = st.number_input("Education (Years)", 10, 20)
experience = st.number_input("Experience", 0, 40)



if st.button("Predict"):
    salary = model.predict([[age, education, experience]])
    st.write("Predicted Salary:", salary[0])
