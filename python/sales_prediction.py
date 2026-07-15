import pandas as pd
from sklearn.linear_model import LinearRegression

import numpy as np
import streamlit as st
import csv

#slider

st.set_page_config(
    page_title="Employeesales prediction",
    page_icon="@",
    layout="wide"
)


df=pd.read_csv("salary.csv")


x = df[["Experience"]]
y =df["Salary"]

model=LinearRegression()
model.fit(x,y)

experience=st.slider(
    "experience", 0, 30, 5
)

if st.button("Predict"):
    salary = model.predict([[experience]])
    st.write("Predicted Salary:", salary[0])
